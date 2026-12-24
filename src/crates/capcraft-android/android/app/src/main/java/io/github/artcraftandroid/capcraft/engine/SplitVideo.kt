// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 CapCraft contributors

package io.github.artcraftandroid.capcraft.engine

import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import java.io.File
import java.nio.ByteBuffer

/**
 * Where to cut a video whose keyframes are at [keys] (microseconds, in order) so that no part is
 * longer than [longest]: at the last keyframe that still fits. Each part starts where the one
 * before ends. A stretch with no keyframe in reach runs to the next there is, as a part can only
 * start on one.
 */
internal fun partStarts(keys: List<Long>, end: Long, longest: Long): List<Long> {
    val starts = mutableListOf(keys.firstOrNull() ?: 0L)
    while (end - starts.last() > longest) {
        val from = starts.last()
        val next = keys.lastOrNull { it > from && it - from <= longest } ?: keys.firstOrNull { it > from } ?: break
        starts += next
    }
    return starts
}

/**
 * Cuts the finished [video] into files of at most [seconds] each beside it, copying the pictures
 * and the sound as they are: nothing is encoded again. A video that already fits comes back whole.
 */
fun splitVideo(video: File, seconds: Int): List<File> {
    val keys = mutableListOf<Long>()
    var end = 0L
    extract(video, "video/") { from, track ->
        end = from.getTrackFormat(track).getLong(MediaFormat.KEY_DURATION)
        while (from.sampleTime >= 0) {
            if (from.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0) keys += from.sampleTime
            from.advance()
        }
    } ?: return listOf(video)
    val starts = partStarts(keys.sorted(), end, seconds * 1_000_000L)
    if (starts.size < 2) return listOf(video)
    val parts = starts.indices.map { File(video.parentFile, "${video.nameWithoutExtension}_part${it + 1}.${video.extension}") }
    try {
        starts.forEachIndexed { i, start -> copyPart(video, parts[i], start, starts.getOrNull(i + 1) ?: Long.MAX_VALUE) }
    } catch (e: Exception) {
        parts.forEach { it.delete() }
        throw e
    }
    video.delete()
    return parts
}

/** One track of the source on its way into a part. */
private class Lane(val from: MediaExtractor, val to: Int, val picture: Boolean)

private fun copyPart(video: File, part: File, start: Long, end: Long) {
    val muxer = MediaMuxer(part.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
    val open = mutableListOf<MediaExtractor>()
    try {
        var room = 1 shl 20
        val lanes = listOf("video/", "audio/").mapNotNull { kind ->
            val from = MediaExtractor().also { open += it }
            from.setDataSource(video.path)
            val track = from.trackOf(kind) ?: return@mapNotNull null
            val format = from.getTrackFormat(track)
            if (format.containsKey(MediaFormat.KEY_MAX_INPUT_SIZE)) room = maxOf(room, format.getInteger(MediaFormat.KEY_MAX_INPUT_SIZE))
            from.selectTrack(track)
            from.seekTo(start, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
            while (from.sampleTime in 0 until start) from.advance()
            Lane(from, muxer.addTrack(format), kind == "video/")
        }
        muxer.start()
        val buffer = ByteBuffer.allocateDirect(room)
        val info = MediaCodec.BufferInfo()
        // a picture's part ends on the keyframe the next one starts with: frames before it may be shown after it was read
        fun over(lane: Lane): Boolean {
            val at = lane.from.sampleTime
            return at < 0 || at >= end && (!lane.picture || lane.from.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0)
        }
        while (true) {
            // whichever track is behind goes next, so the two stay side by side in the file
            val lane = lanes.filterNot(::over).minByOrNull { it.from.sampleTime } ?: break
            val size = lane.from.readSampleData(buffer, 0)
            if (size < 0) break
            val sync = lane.from.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0
            info.set(0, size, (lane.from.sampleTime - start).coerceAtLeast(0), if (sync) MediaCodec.BUFFER_FLAG_KEY_FRAME else 0)
            muxer.writeSampleData(lane.to, buffer, info)
            lane.from.advance()
        }
        muxer.stop()
    } finally {
        open.forEach { it.release() }
        muxer.release()
    }
}

private fun MediaExtractor.trackOf(kind: String): Int? =
    (0 until trackCount).firstOrNull { getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith(kind) == true }

/** Runs [block] over the first track of [kind] in [file]; null when it has none. */
private fun <T> extract(file: File, kind: String, block: (MediaExtractor, Int) -> T): T? {
    val from = MediaExtractor()
    try {
        from.setDataSource(file.path)
        val track = from.trackOf(kind) ?: return null
        from.selectTrack(track)
        return block(from, track)
    } finally {
        from.release()
    }
}
