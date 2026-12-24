// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 CapCraft contributors

package io.github.artcraftandroid.capcraft.ui.home

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.lifecycle.awaitInstance
import androidx.camera.video.FallbackStrategy
import androidx.camera.video.FileOutputOptions
import androidx.camera.video.Quality
import androidx.camera.video.QualitySelector
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.camera.view.PreviewView
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.scrollBy
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.material3.Text
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import io.github.artcraftandroid.capcraft.ui.Glyph
import io.github.artcraftandroid.capcraft.ui.LucideIcons
import io.github.artcraftandroid.capcraft.ui.Palette
import io.github.artcraftandroid.capcraft.ui.Type
import java.io.File

private const val PREFS = "prompter"
private const val SCRIPT = "script"
private const val PACE = "pace"

/** Words a minute the script can roll at: slow and careful to a quick talker. */
private val PACES = listOf(90, 120, 150, 180)

private fun granted(context: Context) = listOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO)
    .all { ContextCompat.checkSelfPermission(context, it) == PackageManager.PERMISSION_GRANTED }

/**
 * Filming with a script: it is written first, then rolls beside the lens while the camera records.
 * [onFilmed] gets the finished video. The script is on the screen only, never in the picture.
 */
@Composable
fun PrompterCamera(onClose: () -> Unit, onFilmed: (Uri) -> Unit) {
    val context = LocalContext.current
    val prefs = remember { context.getSharedPreferences(PREFS, Context.MODE_PRIVATE) }
    var script by rememberSaveable { mutableStateOf(prefs.getString(SCRIPT, "").orEmpty()) }
    var filming by rememberSaveable { mutableStateOf(false) }
    var refused by remember { mutableStateOf(false) }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        if (granted(context)) filming = true else refused = true
    }
    if (filming && granted(context)) {
        Filming(script, prefs.getInt(PACE, 120), onPace = { prefs.edit().putInt(PACE, it).apply() }, onBack = { filming = false }, onFilmed = onFilmed)
        return
    }
    BackHandler(onBack = onClose)
    Column(
        Modifier.fillMaxSize().background(Palette.Black).clickable(enabled = false) {}.statusBarsPadding().navigationBarsPadding().imePadding().padding(16.dp),
    ) {
        Row(Modifier.fillMaxWidth().height(44.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(44.dp).clickable(onClick = onClose), contentAlignment = Alignment.CenterStart) {
                Glyph(LucideIcons.X, Palette.Text, size = 24.dp, description = "Close")
            }
            Text("Teleprompter", style = Type.Title)
        }
        Spacer(Modifier.height(12.dp))
        BasicTextField(
            value = script,
            onValueChange = { script = it },
            textStyle = Type.Body.copy(fontSize = 17.sp, lineHeight = 25.sp),
            cursorBrush = SolidColor(Palette.Accent),
            decorationBox = { inner ->
                Box {
                    if (script.isEmpty()) Text("Type or paste what you will say. It rolls beside the camera while you film, and isn't in the video.", style = Type.Small)
                    inner()
                }
            },
            modifier = Modifier.fillMaxWidth().weight(1f).clip(RoundedCornerShape(10.dp)).background(Palette.Card).padding(14.dp),
        )
        if (refused) {
            Text("CapCraft needs the camera and the microphone to film. Allow both in the phone's settings.", style = Type.Small, modifier = Modifier.padding(top = 12.dp))
        }
        Spacer(Modifier.height(16.dp))
        val ready = script.isNotBlank()
        Box(
            Modifier.fillMaxWidth().height(46.dp).clip(RoundedCornerShape(8.dp)).background(if (ready) Palette.Accent else Palette.Card).clickable(enabled = ready) {
                prefs.edit().putString(SCRIPT, script).apply()
                if (granted(context)) filming = true else ask.launch(arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO))
            },
            contentAlignment = Alignment.Center,
        ) { Text("Open the camera", style = Type.BodyStrong.copy(fontSize = 16.sp, color = if (ready) Palette.OnAccent else Palette.Disabled)) }
    }
}

@SuppressLint("MissingPermission") // only shown once both are granted
@Composable
private fun Filming(script: String, firstPace: Int, onPace: (Int) -> Unit, onBack: () -> Unit, onFilmed: (Uri) -> Unit) {
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    val capture = remember {
        val quality = QualitySelector.fromOrderedList(listOf(Quality.FHD, Quality.HD), FallbackStrategy.lowerQualityOrHigherThan(Quality.HD))
        VideoCapture.withOutput(Recorder.Builder().setQualitySelector(quality).setAspectRatio(AspectRatio.RATIO_16_9).build())
    }
    val picture = remember { PreviewView(context).apply { scaleType = PreviewView.ScaleType.FIT_CENTER } }
    var front by rememberSaveable { mutableStateOf(true) }
    var both by remember { mutableStateOf(false) }
    var recording by remember { mutableStateOf<Recording?>(null) }
    // between pressing stop and the file being whole
    var closing by remember { mutableStateOf(false) }
    var seconds by remember { mutableIntStateOf(0) }
    var pace by remember { mutableIntStateOf(firstPace) }
    var trouble by remember { mutableStateOf<String?>(null) }
    val scroll = rememberScrollState()

    LaunchedEffect(front) {
        runCatching {
            val cameras = ProcessCameraProvider.awaitInstance(context)
            val hasFront = cameras.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)
            val hasBack = cameras.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)
            both = hasFront && hasBack
            val which = if (front && hasFront || !hasBack) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
            cameras.unbindAll()
            // the shape that is recorded, so what is seen is what is filmed
            val shape = ResolutionSelector.Builder().setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY).build()
            val preview = Preview.Builder().setResolutionSelector(shape).build().also { it.surfaceProvider = picture.surfaceProvider }
            cameras.bindToLifecycle(owner, which, preview, capture)
        }.onFailure {
            if (it is kotlinx.coroutines.CancellationException) throw it
            trouble = "The camera could not be opened."
        }
    }
    // left while recording, by back or by the app closing: the camera is let go of and what was filmed is dropped
    var left by remember { mutableStateOf(false) }
    DisposableEffect(Unit) {
        onDispose {
            left = true
            recording?.stop()
            ProcessCameraProvider.getInstance(context).let { later -> later.addListener({ runCatching { later.get().unbindAll() } }, ContextCompat.getMainExecutor(context)) }
        }
    }
    val view = LocalView.current
    DisposableEffect(Unit) {
        view.keepScreenOn = true
        onDispose { view.keepScreenOn = false }
    }

    fun start() {
        val file = File(File(context.cacheDir, "captures").apply { mkdirs() }, "capture-${System.currentTimeMillis()}.mp4")
        trouble = null
        seconds = 0
        recording = capture.output.prepareRecording(context, FileOutputOptions.Builder(file).build())
            .withAudioEnabled()
            .start(ContextCompat.getMainExecutor(context)) { event ->
                when (event) {
                    is VideoRecordEvent.Status -> seconds = (event.recordingStats.recordedDurationNanos / 1_000_000_000).toInt()
                    is VideoRecordEvent.Finalize -> {
                        recording = null
                        closing = false
                        when {
                            left -> file.delete()
                            // a full phone, say, ends it early with a file that still plays
                            file.length() > 0 && event.error != VideoRecordEvent.Finalize.ERROR_NO_VALID_DATA -> onFilmed(Uri.fromFile(file))
                            else -> {
                                file.delete()
                                trouble = "Nothing was recorded. Try again."
                            }
                        }
                    }
                }
            }
    }

    fun stop() {
        closing = true
        recording?.stop()
    }
    // back while filming ends the take and keeps it, as the button does
    BackHandler { if (recording != null) stop() else onBack() }
    Roll(script, pace, recording != null && !closing, scroll)
    Box(Modifier.fillMaxSize().background(Color.Black).clickable(enabled = false) {}) {
        AndroidView(factory = { picture }, modifier = Modifier.fillMaxSize())
        // at the very top, nearest the lens, so reading looks like looking at it
        Column(Modifier.fillMaxWidth().statusBarsPadding().padding(horizontal = 12.dp, vertical = 6.dp)) {
            Box(
                Modifier.fillMaxWidth().height(190.dp).clip(RoundedCornerShape(12.dp)).background(Color(0x99000000))
                    .verticalScroll(scroll).padding(horizontal = 18.dp, vertical = 14.dp),
            ) {
                // room under the last line, so it too rolls up to where the eye is
                Text(script, style = Type.Title.copy(fontSize = 24.sp, lineHeight = 34.sp, color = Color.White), modifier = Modifier.padding(bottom = 130.dp))
            }
            Row(Modifier.fillMaxWidth().padding(top = 8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                PACES.forEach { words ->
                    val on = words == pace
                    Box(
                        Modifier.clip(RoundedCornerShape(14.dp)).background(if (on) Palette.Accent else Color(0x99000000))
                            .clickable { pace = words; onPace(words) }.padding(horizontal = 12.dp, vertical = 6.dp)
                            .semantics { contentDescription = "$words words a minute" },
                    ) { Text("$words", style = Type.Small.copy(color = if (on) Palette.OnAccent else Color.White)) }
                }
                Text(
                    "words a minute",
                    style = Type.Small.copy(color = Color.White),
                    modifier = Modifier.clip(RoundedCornerShape(14.dp)).background(Color(0x99000000)).padding(horizontal = 12.dp, vertical = 6.dp),
                )
            }
        }
        Column(Modifier.align(Alignment.BottomCenter).fillMaxWidth().navigationBarsPadding().padding(bottom = 24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            val line = trouble ?: if (recording != null) "%d:%02d".format(seconds / 60, seconds % 60) else null
            line?.let { Text(it, style = Type.BodyStrong.copy(color = Color.White), modifier = Modifier.clip(RoundedCornerShape(8.dp)).background(Color(0x99000000)).padding(horizontal = 12.dp, vertical = 5.dp)) }
            Spacer(Modifier.height(16.dp))
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceEvenly, verticalAlignment = Alignment.CenterVertically) {
                val idle = recording == null
                Side(LucideIcons.ChevronLeft, "Back to the script", idle, onBack)
                Box(
                    Modifier.size(72.dp).clip(CircleShape).border(4.dp, Color.White, CircleShape)
                        .clickable(enabled = !closing) { if (idle) start() else stop() }
                        .semantics { contentDescription = if (idle) "Start filming" else "Stop filming" },
                    contentAlignment = Alignment.Center,
                ) {
                    Box(Modifier.size(if (idle) 56.dp else 28.dp).clip(RoundedCornerShape(if (idle) 28.dp else 6.dp)).background(Color(0xFFFF3B4E)))
                }
                Side(LucideIcons.Repeat, "Switch camera", idle && both) { front = !front }
            }
        }
    }
}

/** A round button beside the record button; there but empty when [shown] is false, so nothing moves. */
@Composable
private fun Side(icon: androidx.compose.ui.graphics.vector.ImageVector, label: String, shown: Boolean, onClick: () -> Unit) {
    Box(
        if (shown) Modifier.size(48.dp).clip(CircleShape).background(Color(0x99000000)).clickable(onClick = onClick) else Modifier.size(48.dp),
        contentAlignment = Alignment.Center,
    ) { if (shown) Glyph(icon, Color.White, size = 22.dp, description = label) }
}

/** Rolls [scroll] over [script] at [pace] words a minute while [rolling]; it goes back to the top for each take. */
@Composable
private fun Roll(script: String, pace: Int, rolling: Boolean, scroll: ScrollState) {
    LaunchedEffect(rolling) { if (rolling) scroll.scrollTo(0) }
    LaunchedEffect(rolling, pace, script) {
        if (!rolling) return@LaunchedEffect
        val words = script.split(Regex("\\s+")).count { it.isNotBlank() }.coerceAtLeast(1)
        val length = words * 60f / pace
        var last = withFrameNanos { it }
        // a frame's share is under a pixel at times: what is left over goes to the next
        var owed = 0f
        while (scroll.value < scroll.maxValue || scroll.maxValue == 0) {
            val now = withFrameNanos { it }
            owed += scroll.maxValue * ((now - last) / 1e9f) / length
            last = now
            val whole = owed.toInt()
            if (whole > 0) {
                scroll.scrollBy(whole.toFloat())
                owed -= whole
            }
        }
    }
}
