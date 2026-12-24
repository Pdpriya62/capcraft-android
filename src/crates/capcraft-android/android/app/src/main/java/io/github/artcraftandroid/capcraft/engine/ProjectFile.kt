// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 CapCraft contributors

package io.github.artcraftandroid.capcraft.engine

import android.content.Context
import android.net.Uri
import io.github.artcraftandroid.capcraft.core.ProjectSummary
import io.github.artcraftandroid.capcraft.core.adoptProject
import io.github.artcraftandroid.capcraft.core.dropUnpacked
import io.github.artcraftandroid.capcraft.core.isSafePart
import io.github.artcraftandroid.capcraft.core.projectParts
import io.github.artcraftandroid.capcraft.core.unpackFolder
import java.io.File
import java.io.IOException
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream
import org.json.JSONObject

/** A project as one zip file: written to and read from what the system's file picker gives. */
object ProjectFile {
    const val MIME = "application/zip"

    /** The first entry: which folder the rest was packed from, so its media paths can be put right. */
    private const val ABOUT = "capcraft.json"
    private const val VERSION = 1

    /** The name offered for [project]'s file, without what file systems refuse. */
    fun nameFor(project: ProjectSummary): String =
        project.name.replace(Regex("[\\\\/:*?\"<>|\\p{Cntrl}]"), " ").trim().ifEmpty { "Project" } + ".capcraft.zip"

    /** Writes the project in [folder] to [to]. [onProgress] is told how much of it is done, 0 to 1. */
    fun pack(context: Context, folder: String, to: Uri, onProgress: (Float) -> Unit) {
        val parts = projectParts(folder).map { it to File(folder, it) }
        val total = parts.sumOf { it.second.length() }.coerceAtLeast(1)
        var done = 0L
        try {
            val out = context.contentResolver.openOutputStream(to, "wt") ?: throw IOException("That place can't be written to.")
            ZipOutputStream(out.buffered()).use { zip ->
                // videos and photos don't get smaller, so nothing is spent on trying
                zip.setLevel(0)
                zip.putNextEntry(ZipEntry(ABOUT))
                zip.write(JSONObject().put("version", VERSION).put("folder", folder).toString().toByteArray())
                zip.closeEntry()
                val buffer = ByteArray(1 shl 17)
                for ((name, file) in parts) {
                    zip.putNextEntry(ZipEntry(name))
                    file.inputStream().use { from ->
                        while (true) {
                            val n = from.read(buffer)
                            if (n < 0) break
                            zip.write(buffer, 0, n)
                            done += n
                            onProgress(done.toFloat() / total)
                        }
                    }
                    zip.closeEntry()
                }
            }
        } catch (e: Exception) {
            // half a file would look like a backup
            runCatching { android.provider.DocumentsContract.deleteDocument(context.contentResolver, to) }
            throw e
        }
    }

    /** Makes a new project of the file at [from]. Whatever goes wrong leaves nothing behind. */
    fun unpack(context: Context, from: Uri): ProjectSummary {
        val folder = unpackFolder()
        try {
            var packedFrom: String? = null
            val stream = context.contentResolver.openInputStream(from) ?: throw IOException("That file can't be read.")
            ZipInputStream(stream.buffered()).use { zip ->
                while (true) {
                    val entry = zip.nextEntry ?: break
                    if (entry.isDirectory) continue
                    if (entry.name == ABOUT) {
                        val about = JSONObject(zip.readBytes().decodeToString())
                        if (about.getInt("version") > VERSION) throw IOException("That file is from a newer CapCraft.")
                        packedFrom = about.getString("folder")
                        continue
                    }
                    // ours says what it is first: anything else is another kind of zip
                    if (packedFrom == null) throw IOException("There is no project in that file.")
                    if (!isSafePart(entry.name)) throw IOException("That file is damaged.")
                    val place = File(folder, entry.name)
                    place.parentFile?.mkdirs()
                    place.outputStream().use { zip.copyTo(it, 1 shl 17) }
                }
            }
            return adoptProject(folder, packedFrom ?: throw IOException("There is no project in that file."))
        } catch (e: Exception) {
            dropUnpacked(folder)
            throw e
        }
    }
}
