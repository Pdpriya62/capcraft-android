// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 CapCraft contributors

//! Fit and Fill: how the main track's pictures sit in the frame. A frame
//! given another shape leaves bars beside pictures shot for the old one;
//! Fill grows each until it covers the frame, Fit shows the whole of it.

use concat_project::Command;
use concat_project::model::{Clip, Framing, KeyProperty, Project, VideoSettings};

use crate::MobileError;
use crate::library::even;
use crate::session::{MobileSession, TimelineView};

/// How the main track's pictures sit in the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FrameFit {
    /// Each whole in the frame.
    Fit,
    /// Each covering the frame.
    Fill,
    /// Each the frame's own shape: whole and covering at once.
    Same,
    /// Some one way and some the other, or placed by hand.
    Mixed,
    /// No picture on the main track to say it of.
    Empty,
}

/// The main track's pictures that Fit and Fill size: all but those whose
/// scale or position is keyed, which move as the user, or Auto reframe,
/// set them to.
fn pictures(project: &Project) -> impl Iterator<Item = &Clip> {
    let timeline = project.active();
    let main = timeline.tracks.first().map(|track| track.id.as_str());
    timeline
        .clips
        .iter()
        .map(AsRef::as_ref)
        .filter(move |clip: &&Clip| {
            Some(clip.track_id.as_str()) == main
                && clip.kind.is_visual()
                && ![
                    KeyProperty::Scale,
                    KeyProperty::OffsetX,
                    KeyProperty::OffsetY,
                ]
                .into_iter()
                .any(|property| clip.is_keyed(property))
        })
}

#[uniffi::export]
impl MobileSession {
    /// Sets the frame to `width` by `height` and sizes the main track's
    /// pictures to it, each covering it (`fill`) or whole inside it,
    /// centred: one undo step. A picture whose scale or position has
    /// keyframes is left as it is.
    pub fn set_framing(
        &self,
        width: u32,
        height: u32,
        fill: bool,
    ) -> Result<TimelineView, MobileError> {
        let commands = self.with_session(|session| {
            let project = session.project();
            let video = VideoSettings {
                width: even(width),
                height: even(height),
                ..project.active().video
            };
            let framing = if fill { Framing::Fill } else { Framing::Fit };
            // the frame first: a picture is sized to the frame it finds
            let mut commands = vec![Command::SetTimelineVideo {
                timeline_id: project.active_timeline_id.clone(),
                video,
            }];
            commands.extend(pictures(project).map(|clip| Command::FrameClip {
                clip_id: clip.id.clone(),
                framing,
                at: 0.0,
            }));
            Ok(commands)
        })?;
        self.run(commands)
    }

    /// How the main track's pictures sit in the frame now.
    pub fn framing(&self) -> Result<FrameFit, MobileError> {
        self.with_session(|session| {
            let project = session.project();
            let video = &project.active().video;
            let frame = (video.width, video.height);
            let (mut any, mut fit, mut fill) = (false, true, true);
            for clip in pictures(project) {
                let Some(media) = project.media_by_id(&clip.media_id) else {
                    continue;
                };
                let size = (media.width, media.height);
                let centred = clip.offset_x.abs() < 1e-4
                    && clip.offset_y.abs() < 1e-4
                    && (clip.stretch_x - 1.0).abs() < 1e-4
                    && (clip.stretch_y - 1.0).abs() < 1e-4;
                let sits = |framing| {
                    centred
                        && clip
                            .framing_scale(framing, size, frame, 0.0)
                            .is_some_and(|scale| (scale - clip.scale).abs() < 1e-3)
                };
                any = true;
                fit &= sits(Framing::Fit);
                fill &= sits(Framing::Fill);
            }
            Ok(match (any, fit, fill) {
                (false, ..) => FrameFit::Empty,
                (true, true, true) => FrameFit::Same,
                (true, true, false) => FrameFit::Fit,
                (true, false, true) => FrameFit::Fill,
                (true, false, false) => FrameFit::Mixed,
            })
        })
    }
}
