// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 CapCraft contributors

//! A template from a video: where a finished video cuts from shot to shot,
//! and a project with the same cuts, frame and sound filled with other
//! clips.
//!
//! What a finished video shows is all there is to go on, so its titles,
//! effects and cut-outs do not come along. The video can come from the
//! phone, or from the public page of a VN template, which a VN code names.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

use concat_media::{DecodeOptions, Decoder, FrameSource};
use concat_project::Command;
use concat_project::commands::{ClipPatch, TrimEdge};
use concat_project::model::MediaKind;

use crate::lanes;
use crate::session::{MobileSession, TimelineView};
use crate::{MobileError, micros, seconds};

/// The width frames are compared at.
const WIDTH: u32 = 64;
/// The shortest shot: cuts closer than this are one flicker, not two shots.
const SHORTEST: f64 = 0.2;
/// How far a frame's colours must be from the last one's (of 255) to be another shot.
const JUMP: f64 = 22.0;
/// How many times the change usual around it a cut must be: a fast pan changes every frame.
const STANDS_OUT: f64 = 2.5;
/// How many frames either way "around it" is.
const AROUND: usize = 6;
/// How near black or white (of 255) a frame is blank.
const BLANK: f64 = 8.0;
/// How far from it a shot gets at some point, so a dark one is not taken for a blank.
const SEEN: f64 = 20.0;
/// The longest blank that is a fade from one shot to the next; a longer one is a shot.
const FADE: f64 = 0.5;
/// The largest sample video fetched for a code.
const MOST_BYTES: u64 = 200 * 1024 * 1024;

/// The length of each shot of the video at `path`, in order.
#[uniffi::export]
pub fn shot_lengths(path: String) -> Result<Vec<i64>, MobileError> {
    let info =
        concat_media::probe(&path).map_err(|error| MobileError::Failed(error.to_string()))?;
    let video = info
        .video
        .as_ref()
        .ok_or_else(|| MobileError::Failed("That file has no picture.".to_owned()))?;
    let fps = video.frame_rate.fps().as_f64().max(1.0);
    let height = (WIDTH * video.height / video.width.max(1)).clamp(2, 4 * WIDTH) / 2 * 2;
    let options = DecodeOptions {
        size: Some((WIDTH, height)),
        frame_rate: Some(video.frame_rate),
        ..DecodeOptions::default()
    }
    .in_software()
    .threaded(2);
    let mut decoder =
        Decoder::open(&path, &options).map_err(|error| MobileError::Failed(error.to_string()))?;
    let mut last: Option<Vec<u8>> = None;
    let mut changes = Vec::new();
    let mut light = Vec::new();
    while let Some(frame) = decoder
        .next_frame()
        .map_err(|error| MobileError::Failed(error.to_string()))?
    {
        let step = frame.bytes_per_pixel();
        let high = usize::from(step == 8);
        let now: Vec<u8> = frame
            .pixels()
            .chunks_exact(step)
            .flat_map(|pixel| [0, 1, 2].map(|c| pixel[c * (step / 4) + high]))
            .collect();
        changes.push(last.as_ref().map_or(0.0, |before| difference(before, &now)));
        let mean = now.iter().map(|&v| f64::from(v)).sum::<f64>() / now.len().max(1) as f64;
        light.push(mean.min(255.0 - mean));
        last = Some(now);
    }
    if changes.len() < 2 {
        // a photo template's sample is a picture
        return Err(MobileError::Failed(
            "That is a picture, not a video.".to_owned(),
        ));
    }
    let end = changes.len() as f64 / fps;
    let mut found = cuts(&changes, fps);
    found.extend(fades(&light, fps));
    found.sort_by(f64::total_cmp);
    let mut starts = vec![0.0];
    for at in found {
        if at - starts[starts.len() - 1] >= SHORTEST - 1e-6 && end - at >= SHORTEST - 1e-6 {
            starts.push(at);
        }
    }
    starts.push(end);
    Ok(starts
        .windows(2)
        .map(|pair| micros(pair[1] - pair[0]))
        .collect())
}

/// How far apart two frames' colours are, on average, of 255.
fn difference(a: &[u8], b: &[u8]) -> f64 {
    let sum: u64 = a
        .iter()
        .zip(b)
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    sum as f64 / a.len().max(1) as f64
}

/// The times of the cuts among `changes`, how far each frame is from the one before.
fn cuts(changes: &[f64], fps: f64) -> Vec<f64> {
    let mut found: Vec<f64> = Vec::new();
    for (index, &change) in changes.iter().enumerate() {
        let from = index.saturating_sub(AROUND);
        let to = (index + AROUND + 1).min(changes.len());
        // the middle one of those around it, so a second cut nearby does not hide this one
        let mut around: Vec<f64> = (from..to)
            .filter(|&other| other != index)
            .map(|other| changes[other])
            .collect();
        around.sort_by(f64::total_cmp);
        let usual = around.get(around.len() / 2).copied().unwrap_or(0.0);
        let at = index as f64 / fps;
        if change >= JUMP
            && change >= usual * STANDS_OUT
            && at - found.last().copied().unwrap_or(0.0) >= SHORTEST - 1e-6
        {
            found.push(at);
        }
    }
    found
}

/// The times shots change through a blank, from how far each frame is from
/// black or white, whichever is nearer.
fn fades(light: &[f64], fps: f64) -> Vec<f64> {
    // the blanks, as first frame and the frame after the last
    let mut blanks: Vec<(usize, usize)> = Vec::new();
    let mut index = 0;
    while index < light.len() {
        if light[index] >= BLANK {
            index += 1;
            continue;
        }
        let from = index;
        while index < light.len() && light[index] < BLANK {
            index += 1;
        }
        match blanks.last_mut() {
            // nothing was seen since the last one: still the same blank
            Some(last) if light[last.1..from].iter().all(|&v| v < SEEN) => last.1 = index,
            _ => blanks.push((from, index)),
        }
    }
    // nor before the first, nor after the last
    if let Some(first) = blanks.first_mut()
        && light[..first.0].iter().all(|&v| v < SEEN)
    {
        first.0 = 0;
    }
    if let Some(last) = blanks.last_mut()
        && light[last.1..].iter().all(|&v| v < SEEN)
    {
        last.1 = light.len();
    }
    let mut found = Vec::new();
    for (from, to) in blanks {
        let inside = from > 0 && to < light.len();
        if inside && (to - from) as f64 / fps <= FADE {
            found.push((from + to) as f64 / 2.0 / fps);
        } else if (to - from) as f64 / fps > FADE {
            found.extend(
                [from, to]
                    .into_iter()
                    .filter(|&at| at > 0 && at < light.len())
                    .map(|at| at as f64 / fps),
            );
        }
    }
    found
}

/// One stretch of one clip: which clip, from where in it, for how long.
#[derive(Debug, PartialEq)]
struct Piece {
    clip: usize,
    from: f64,
    length: f64,
}

/// `shots` filled from clips of `lengths` (None for a photo, which lasts as
/// long as asked), in turn and from the first again when they run out; a
/// clip used again goes on from where it was left. A clip too short for its
/// shot is followed by the next, so the shots after it stay on time.
fn fill(shots: &[f64], lengths: &[Option<f64>]) -> Vec<Piece> {
    const LEAST: f64 = 0.05;
    let mut used = vec![0.0; lengths.len()];
    let mut pieces = Vec::new();
    if !lengths
        .iter()
        .any(|length| length.is_none_or(|length| length > 2.0 * LEAST))
    {
        return pieces;
    }
    let mut next = 0;
    // a moment too short for a clip of its own goes to the next shot
    let mut left = 0.0;
    for &shot in shots {
        left += shot;
        while left > LEAST {
            let clip = next % lengths.len();
            next += 1;
            let length = match lengths[clip] {
                None => left,
                Some(whole) if whole <= 2.0 * LEAST => continue,
                Some(whole) => {
                    // from the start again when what is left of it is too short, and it need not be
                    if whole - used[clip] < left.min(whole) - 1e-6 {
                        used[clip] = 0.0;
                    }
                    left.min(whole - used[clip])
                }
            };
            pieces.push(Piece {
                clip,
                from: used[clip],
                length,
            });
            used[clip] += length;
            left -= length;
        }
    }
    pieces
}

#[uniffi::export]
impl MobileSession {
    /// Fills an empty project like the video at `sample`: its frame, a shot
    /// of `media_ids`' clips for each of `shots` (as [`shot_lengths`] gives
    /// them) and, with `sound`, its sound under them, theirs turned off.
    pub fn fill_like(
        &self,
        sample: String,
        shots: Vec<i64>,
        media_ids: Vec<String>,
        sound: bool,
    ) -> Result<TimelineView, MobileError> {
        let info = concat_host::media::probe(&sample)?.to_new_media();
        let sound = if sound && info.has_audio {
            Some(self.import_sound(sample)?.id)
        } else {
            None
        };
        let shots: Vec<f64> = shots.into_iter().map(seconds).collect();
        let mut state = self.lock();
        let project = state.session.project();
        let main = project
            .active()
            .tracks
            .first()
            .map(|track| track.id.clone())
            .ok_or_else(|| "the timeline has no lanes".to_owned())?;
        if lanes::main_end(project.active()) > 0.0 {
            return Err(MobileError::Failed(
                "The project already has clips.".to_owned(),
            ));
        }
        let lengths = media_ids
            .iter()
            .map(|id| {
                let item = project
                    .media
                    .iter()
                    .find(|item| &item.id == id)
                    .ok_or_else(|| MobileError::Failed("A clip is gone.".to_owned()))?;
                Ok(match item.kind {
                    MediaKind::Image => None,
                    _ => Some(item.duration.unwrap_or(0.0)),
                })
            })
            .collect::<Result<Vec<_>, MobileError>>()?;
        let pieces = fill(&shots, &lengths);
        if pieces.is_empty() {
            return Err(MobileError::Failed("Those clips are too short.".to_owned()));
        }
        let mut first = Vec::new();
        if let (Some(width), Some(height)) = (info.width, info.height) {
            let mut video = project.active().video;
            (video.width, video.height) = crate::session::fit_frame(width, height);
            first.push(Command::SetTimelineVideo {
                timeline_id: project.active_timeline_id.clone(),
                video,
            });
        }
        let gesture = self.gesture();
        let placed = (|| {
            Self::apply_all(&mut state, first, Some(&gesture))?;
            for piece in &pieces {
                let start = lanes::main_end(state.session.project().active());
                let clip_id = Self::apply_all(
                    &mut state,
                    vec![Command::AddClip {
                        media_id: media_ids[piece.clip].clone(),
                        track_id: main.clone(),
                        start,
                        ripple: true,
                    }],
                    Some(&gesture),
                )?
                .ok_or_else(|| "the new clip has no id".to_owned())?;
                let whole = state
                    .session
                    .project()
                    .active()
                    .clips
                    .iter()
                    .find(|clip| clip.id == clip_id)
                    .map_or(0.0, |clip| clip.duration);
                let photo = lengths[piece.clip].is_none();
                let mut commands = Vec::new();
                if !photo && piece.from > 0.0 {
                    commands.push(Command::TrimClip {
                        clip_id: clip_id.clone(),
                        edge: TrimEdge::Start,
                        delta: piece.from,
                        ripple: true,
                    });
                }
                let from = if photo { 0.0 } else { piece.from };
                commands.push(Command::TrimClip {
                    clip_id: clip_id.clone(),
                    edge: TrimEdge::End,
                    delta: piece.length - (whole - from),
                    ripple: true,
                });
                if sound.is_some() {
                    commands.push(Command::UpdateClip {
                        clip_id,
                        patch: ClipPatch {
                            muted: Some(true),
                            ..ClipPatch::default()
                        },
                    });
                }
                Self::apply_all(&mut state, commands, Some(&gesture))?;
            }
            Ok::<_, MobileError>(())
        })();
        state.session.end_gesture();
        placed?;
        let view = Self::changed(&mut state, None);
        drop(state);
        match sound {
            Some(id) => self.add_audio(id, 0),
            None => Ok(view),
        }
    }
}

/// What a scanned code or a shared link names.
#[derive(Debug, PartialEq)]
enum Code {
    /// A VN template's number, which its public page goes by.
    Vn(u64),
    /// A VN template named by a code its public pages do not go by.
    VnPrivate,
    /// A CapCut template.
    CapCut,
    Other,
}

fn read_code(text: &str) -> Code {
    let text = text.trim();
    let lower = text.to_ascii_lowercase();
    if let Some(query) = lower.strip_prefix("vn://template?") {
        return query
            .split('&')
            .find_map(|part| part.strip_prefix("id=")?.parse().ok())
            .map_or(Code::VnPrivate, Code::Vn);
    }
    if let Some((_, page)) = lower.split_once("vlognow.me/templates/detail/") {
        let page = page.split(['?', '#', ' ']).next().unwrap_or_default();
        return page
            .trim_end_matches('/')
            .rsplit('/')
            .next()
            .and_then(|id| id.parse().ok())
            .map_or(Code::Other, Code::Vn);
    }
    if lower.contains("capcut.com/") {
        return Code::CapCut;
    }
    Code::Other
}

/// The sample video a VN template's page shows, from the description of it
/// the page carries for search engines.
fn sample_in(page: &str) -> Option<String> {
    page.split(r#"<script type="application/ld+json">"#)
        .skip(1)
        .filter_map(|rest| rest.split("</script>").next())
        .filter_map(|text| serde_json::from_str::<serde_json::Value>(text).ok())
        .find(|value| value["@type"] == "VideoObject")
        .and_then(|value| value["contentUrl"].as_str().map(str::to_owned))
        .filter(|url| {
            url.strip_prefix("https://")
                .and_then(|rest| rest.split('/').next())
                .is_some_and(|host| host == "vlognow.me" || host.ends_with(".vlognow.me"))
        })
}

fn fetch(url: &str) -> Result<impl Read, MobileError> {
    concat_host::net::get(
        url,
        Duration::from_secs(20),
        Duration::from_secs(30),
        concat_host::net::Trust::System,
        &|request| request.set("User-Agent", "CapCraft"),
    )
    .map(|response| response.into_reader())
    .map_err(|failure| {
        MobileError::Failed(match failure.cause {
            concat_host::net::Cause::Status(404) => {
                "VN has no public page for that template.".to_owned()
            }
            cause => cause.describe(),
        })
    })
}

/// Fetches the sample video of the template `text` (a scanned code or a
/// link) names into `folder`, and answers where it is.
#[uniffi::export]
pub fn fetch_template(text: String, folder: String) -> Result<String, MobileError> {
    let id = match read_code(&text) {
        Code::Vn(id) => id,
        Code::VnPrivate => {
            return Err(MobileError::Failed(
                "Only the VN app can open that code. Save a video made with the template and pick it instead.".to_owned(),
            ));
        }
        Code::CapCut => {
            return Err(MobileError::Failed(
                "CapCut templates open only in CapCut. Save a video made with the template and pick it instead.".to_owned(),
            ));
        }
        Code::Other => {
            return Err(MobileError::Failed(
                "That is not a template code.".to_owned(),
            ));
        }
    };
    let mut page = String::new();
    fetch(&format!(
        "https://vlognow.me/templates/detail/template/{id}"
    ))?
    .take(8 * 1024 * 1024)
    .read_to_string(&mut page)
    .map_err(|error| MobileError::Failed(error.to_string()))?;
    let url = sample_in(&page).ok_or_else(|| {
        MobileError::Failed("That template's page has no sample video.".to_owned())
    })?;
    let target: PathBuf = Path::new(&folder).join(format!("vn-{id}.mp4"));
    let part = target.with_extension("part");
    let written = (|| {
        std::fs::create_dir_all(&folder)?;
        let mut file = std::fs::File::create(&part)?;
        let count = std::io::copy(
            &mut fetch(&url)
                .map_err(|error| std::io::Error::other(error.to_string()))?
                .take(MOST_BYTES + 1),
            &mut file,
        )?;
        if count > MOST_BYTES {
            return Err(std::io::Error::other("The sample video is too large."));
        }
        std::fs::rename(&part, &target)
    })();
    if let Err(error) = written {
        let _ = std::fs::remove_file(&part);
        return Err(MobileError::Failed(error.to_string()));
    }
    Ok(target.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_stands_out_and_a_pan_does_not() {
        let mut changes = vec![2.0; 90];
        changes[30] = 60.0;
        // a second change two frames on is the same cut
        changes[32] = 60.0;
        for change in &mut changes[50..70] {
            *change = 30.0;
        }
        assert_eq!(cuts(&changes, 30.0), [1.0]);
    }

    #[test]
    fn a_fade_through_black_is_a_cut_and_a_dark_shot_is_not() {
        // a title on black for a second, two shots with a fade between, then black
        let mut light = vec![2.0; 30];
        light.extend(vec![60.0; 30]);
        light.extend([30.0, 12.0, 4.0, 1.0, 1.0, 4.0, 12.0, 30.0]);
        light.extend(vec![60.0; 30]);
        light.extend([4.0; 3]);
        assert_eq!(fades(&light, 30.0), [1.0, 64.0 / 30.0]);
        // dark footage that wavers about the line
        let night: Vec<f64> = (0..90).map(|i| 7.0 + f64::from(i % 5)).collect();
        assert!(fades(&night, 30.0).is_empty());
    }

    #[test]
    fn shots_are_filled_in_turn_and_stay_on_time() {
        let pieces = fill(&[1.0, 2.0, 1.0, 4.0], &[Some(5.0), None, Some(0.5)]);
        let piece = |clip, from, length| Piece { clip, from, length };
        assert_eq!(
            pieces,
            [
                piece(0, 0.0, 1.0),
                piece(1, 0.0, 2.0),
                // the third is half as long as its shot: the first goes on from where it was
                piece(2, 0.0, 0.5),
                piece(0, 1.0, 0.5),
                piece(1, 2.0, 4.0),
            ]
        );
        assert!(fill(&[1.0], &[Some(0.0)]).is_empty());
        assert!(fill(&[1.0], &[]).is_empty());
    }

    #[test]
    fn codes_and_links_are_told_apart() {
        assert_eq!(read_code("VN://template?id=897395"), Code::Vn(897_395));
        assert_eq!(
            read_code("https://vlognow.me/templates/detail/only-you/881444?x=1"),
            Code::Vn(881_444)
        );
        assert_eq!(
            read_code("VN://template?uuid=756306eaf3c44c48a7fe41c68663fd61"),
            Code::VnPrivate
        );
        assert_eq!(read_code("https://www.capcut.com/t/Zs8abc/"), Code::CapCut);
        assert_eq!(read_code("upi://pay?pa=x"), Code::Other);
    }

    #[test]
    fn the_sample_is_taken_from_vns_own_hosts_alone() {
        let page = |url: &str| {
            format!(
                r#"<script type="application/ld+json">{{"@type":"BreadcrumbList"}}</script><script type="application/ld+json">{{"@type":"VideoObject","contentUrl":"{url}"}}</script>"#
            )
        };
        let own = "https://a.cf.vlognow.me/public-media/1/3/x.mp4";
        assert_eq!(sample_in(&page(own)).as_deref(), Some(own));
        for other in [
            "http://a.cf.vlognow.me/x.mp4",
            "https://vlognow.me.example.com/x.mp4",
            "https://example.com/vlognow.me/x.mp4",
        ] {
            assert_eq!(sample_in(&page(other)), None);
        }
        assert_eq!(sample_in("<html></html>"), None);
    }
}
