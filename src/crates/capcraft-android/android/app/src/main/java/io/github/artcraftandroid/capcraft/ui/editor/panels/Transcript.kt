package io.github.artcraftandroid.capcraft.ui.editor.panels

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.github.artcraftandroid.capcraft.core.SpeechListener
import io.github.artcraftandroid.capcraft.core.SpeechModel
import io.github.artcraftandroid.capcraft.core.TimelineView
import io.github.artcraftandroid.capcraft.core.TranscriptLine
import io.github.artcraftandroid.capcraft.core.TranscriptListener
import io.github.artcraftandroid.capcraft.core.TranscriptWord
import io.github.artcraftandroid.capcraft.core.cancelSpeech
import io.github.artcraftandroid.capcraft.core.captionModels
import io.github.artcraftandroid.capcraft.core.downloadSpeechModel
import io.github.artcraftandroid.capcraft.engine.Threads
import io.github.artcraftandroid.capcraft.engine.clock
import io.github.artcraftandroid.capcraft.engine.userMessage
import io.github.artcraftandroid.capcraft.ui.Glyph
import io.github.artcraftandroid.capcraft.ui.LucideIcons
import io.github.artcraftandroid.capcraft.ui.Palette
import io.github.artcraftandroid.capcraft.ui.Type
import io.github.artcraftandroid.capcraft.ui.editor.EditorViewModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * The transcript: what is said on the timeline, line by line, to edit the video by its words. A
 * tap on a line moves the playhead there; deleting a line takes its stretch out of the main track
 * and the rest closes up. Heard on the phone, as the captions are.
 */
@Composable
fun TranscriptPanel(vm: EditorViewModel) {
    val scope = rememberCoroutineScope()
    var model by remember { mutableStateOf<SpeechModel?>(null) }
    var job by remember { mutableStateOf<Pair<String, Float>?>(null) }
    var refresh by remember { mutableStateOf(0) }
    // set by a finished download, so transcribing follows on its own
    var then by remember { mutableStateOf(false) }
    val lines = vm.transcript

    LaunchedEffect(refresh) {
        model = withContext(Threads.thumbnails) {
            // not the tiny model: it leaves the ums out, and times words too loosely to cut by
            runCatching { captionModels().firstOrNull { it.id == "base" } }.getOrNull()
        }
    }
    DisposableEffect(Unit) { onDispose { if (job != null) runCatching { cancelSpeech() } } }

    fun stageName(stage: String) = when (stage) {
        "download" -> "Downloading"
        "unpack" -> "Unpacking"
        "read" -> "Reading the sound"
        "load" -> "Loading"
        else -> "Listening"
    }

    val listener = remember {
        object : TranscriptListener {
            override fun onProgress(fraction: Float, stage: String) {
                scope.launch(Dispatchers.Main) { job = stageName(stage) to fraction }
            }

            override fun onDone(lines: List<TranscriptLine>) {
                scope.launch(Dispatchers.Main) {
                    job = null
                    vm.keepTranscript(lines)
                    if (lines.isEmpty()) vm.message = "No speech was found"
                }
            }

            override fun onFailed(message: String) {
                scope.launch(Dispatchers.Main) {
                    job = null
                    vm.message = message
                }
            }
        }
    }
    val download = remember {
        object : SpeechListener {
            override fun onProgress(fraction: Float, stage: String) {
                scope.launch(Dispatchers.Main) { job = stageName(stage) to fraction }
            }

            override fun onDone(result: TimelineView?) {
                scope.launch(Dispatchers.Main) {
                    job = null
                    then = true
                    refresh++
                }
            }

            override fun onFailed(message: String) {
                scope.launch(Dispatchers.Main) {
                    job = null
                    vm.message = message
                }
            }
        }
    }

    fun transcribe() {
        val m = model ?: return
        if (!m.downloaded) {
            job = "Downloading" to 0f
            runCatching { downloadSpeechModel(m.id, m.family, download) }.onFailure { job = null; vm.message = it.userMessage }
            return
        }
        val s = vm.session ?: return
        job = "Reading the sound" to 0f
        scope.launch(Threads.commands) {
            runCatching { s.transcript(m.id, listener) }
                .onFailure { e -> launch(Dispatchers.Main) { job = null; vm.message = e.userMessage } }
        }
    }
    LaunchedEffect(model) {
        if (then && model?.downloaded == true) {
            then = false
            transcribe()
        }
    }

    // the words of a line picked to be cut
    var picked by remember { mutableStateOf(setOf<TranscriptWord>()) }

    /** Takes [words] out of the video, as one undo step; the lines after them come forward to match. */
    fun cut(words: List<TranscriptWord>) {
        val all = vm.transcript ?: return
        if (words.isEmpty()) return
        vm.keepTranscript(all)
        // a cut moves the words after it, so what else was picked no longer names them
        picked = emptySet()
        vm.edit {
            val done = cutWords(words, all)
            scope.launch(Dispatchers.Main) { vm.keepTranscript(done.lines, done.view) }
            done.view
        }
    }

    // the hesitations found, while they are looked over before the cut, and those ticked off to stay
    var reviewing by remember { mutableStateOf(false) }
    var staying by remember { mutableStateOf(setOf<TranscriptWord>()) }
    val fillers = lines.orEmpty().flatMap { it.words }.filter { it.filler }

    PanelFrame("Transcript", vm, tall = true, titleOnTop = true, left = {
        if (reviewing && job == null) {
            val going = fillers - staying
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    "Back",
                    style = Type.Small.copy(color = Palette.DockText),
                    modifier = Modifier.clickable { reviewing = false }.padding(8.dp),
                )
                Text(
                    "Cut ${going.size}",
                    style = Type.Small.copy(color = if (going.isEmpty()) Palette.Disabled else Palette.Accent),
                    modifier = Modifier.clickable(enabled = going.isNotEmpty()) { cut(going); reviewing = false }.padding(8.dp),
                )
            }
        } else if (picked.isNotEmpty() && job == null) {
            Text(
                if (picked.size == 1) "Cut 1 word" else "Cut ${picked.size} words",
                style = Type.Small.copy(color = Palette.Accent),
                modifier = Modifier.clickable { cut(picked.toList()) }.padding(8.dp),
            )
        } else if (lines != null && job == null) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    "Again",
                    style = Type.Small.copy(color = Palette.DockText),
                    modifier = Modifier.clickable { transcribe() }.padding(8.dp),
                )
            }
        }
    }) {
        val running = job
        when {
            running != null -> Column(Modifier.fillMaxSize().padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                Spacer(Modifier.height(30.dp))
                Text("${running.first} ${(running.second * 100).toInt()}%", style = Type.BodyStrong)
                Spacer(Modifier.height(12.dp))
                Box(Modifier.fillMaxWidth().height(4.dp).clip(RoundedCornerShape(2.dp)).background(Color(0xFF3A3A3A))) {
                    Box(Modifier.fillMaxWidth(running.second.coerceIn(0f, 1f)).height(4.dp).background(Palette.Accent))
                }
                Spacer(Modifier.height(16.dp))
                Text(
                    "Stop",
                    style = Type.BodyStrong.copy(color = Palette.DockText),
                    modifier = Modifier.clickable { runCatching { cancelSpeech() }; job = null }.padding(8.dp),
                )
            }
            lines == null -> Column(Modifier.fillMaxSize().padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                Spacer(Modifier.height(24.dp))
                Glyph(LucideIcons.FileText, Palette.DockText, size = 34.dp)
                Spacer(Modifier.height(14.dp))
                Text(
                    "Turn what is said into text, then cut the video by deleting its lines or single words.",
                    style = Type.Body.copy(color = Palette.Text, textAlign = TextAlign.Center),
                )
                Spacer(Modifier.height(22.dp))
                val m = model
                Box(
                    Modifier.fillMaxWidth().height(46.dp).clip(RoundedCornerShape(8.dp)).background(Palette.Accent)
                        .clickable(enabled = m != null) { transcribe() },
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        if (m != null && !m.downloaded) "Download and transcribe (%.0f MB)".format(m.sizeBytes.toLong() / 1_048_576.0) else "Transcribe",
                        style = Type.BodyStrong.copy(fontSize = 16.sp, color = Palette.OnAccent),
                    )
                }
                Spacer(Modifier.height(8.dp))
                Text("Made on this phone; nothing is uploaded.", style = Type.Tiny.copy(color = Palette.TextSecondary))
            }
            lines.isEmpty() -> Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Text("No speech was found", style = Type.Body.copy(color = Palette.TextSecondary))
            }
            reviewing -> LazyColumn(Modifier.fillMaxSize().padding(horizontal = 8.dp)) {
                items(fillers, key = { "${it.startUs}-${it.text}" }) { word ->
                    val going = word !in staying
                    Row(
                        Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp))
                            .clickable {
                                staying = if (going) staying + word else staying - word
                                vm.scrub(word.startUs)
                            }
                            .padding(horizontal = 10.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(clock(word.startUs), style = Type.Small.copy(fontSize = 12.sp, color = Palette.TextSecondary), modifier = Modifier.width(46.dp))
                        Text(
                            word.text,
                            style = Type.Body.copy(fontSize = 15.sp, color = if (going) Palette.Text else Palette.TextSecondary),
                            modifier = Modifier.weight(1f),
                        )
                        Glyph(
                            if (going) LucideIcons.SquareCheckBig else LucideIcons.Square,
                            if (going) Palette.Accent else Palette.TextSecondary,
                            size = 20.dp,
                            description = if (going) "Will be cut" else "Will stay",
                        )
                    }
                }
            }
            else -> LazyColumn(Modifier.fillMaxSize().padding(horizontal = 8.dp)) {
                item(key = "remove") {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        // the quiet between what is said, cut out; the lines move up to match
                        Text(
                            "Remove pauses",
                            style = Type.Small.copy(color = Palette.Accent),
                            modifier = Modifier.clickable {
                                vm.keepTranscript(lines)
                                picked = emptySet()
                                vm.edit {
                                    val done = removePauses(400_000, lines)
                                    scope.launch(Dispatchers.Main) { vm.keepTranscript(done.lines, done.view) }
                                    done.view
                                }
                            }.padding(horizontal = 10.dp, vertical = 8.dp),
                        )
                        // the ums and uhs, listed before any is cut, as some languages have a word that looks like one
                        Text(
                            "Remove fillers",
                            style = Type.Small.copy(color = Palette.Accent),
                            modifier = Modifier.clickable {
                                if (fillers.isEmpty()) {
                                    vm.message = "No ums or uhs were found"
                                } else {
                                    staying = emptySet()
                                    reviewing = true
                                }
                            }.padding(horizontal = 10.dp, vertical = 8.dp),
                        )
                    }
                }
                items(lines, key = { "${it.startUs}-${it.text}" }) { line ->
                    val now = vm.playhead in line.startUs until line.endUs
                    Row(
                        Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp))
                            .background(if (now) Color(0xFF2F3A3C) else Color.Transparent)
                            .clickable { vm.scrub(line.startUs) }
                            .padding(start = 10.dp, top = 10.dp, bottom = 10.dp, end = 2.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(clock(line.startUs), style = Type.Small.copy(fontSize = 12.sp, color = Palette.TextSecondary), modifier = Modifier.width(46.dp))
                        // the line under the playhead comes apart into its words, to pick those to cut
                        if (now || line.words.any { it in picked }) {
                            FlowRow(Modifier.weight(1f)) {
                                line.words.forEach { word ->
                                    val going = word in picked
                                    Text(
                                        word.text,
                                        style = Type.Body.copy(
                                            fontSize = 15.sp,
                                            color = if (going) Palette.TextSecondary else Palette.Accent,
                                            textDecoration = if (going) TextDecoration.LineThrough else null,
                                        ),
                                        modifier = Modifier.clip(RoundedCornerShape(4.dp))
                                            .clickable { picked = if (going) picked - word else picked + word }
                                            .padding(horizontal = 3.dp, vertical = 4.dp),
                                    )
                                }
                            }
                        } else {
                            Text(line.text, style = Type.Body.copy(fontSize = 15.sp, color = Palette.Text), modifier = Modifier.weight(1f))
                        }
                        Box(
                            Modifier.size(38.dp).clip(CircleShape).clickable { cut(line.words) },
                            contentAlignment = Alignment.Center,
                        ) { Glyph(LucideIcons.Trash2, Palette.TextSecondary, size = 18.dp, description = "Cut this line") }
                    }
                }
            }
        }
    }
}
