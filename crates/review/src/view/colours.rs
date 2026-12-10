//! Overlay and timeline colours, matching the legend.

use gpui_kit::{Hsla, rgb};

use crate::session::BoxKind;

pub(super) fn confirmed() -> Hsla {
    rgb(0x1baf7a).into()
}

pub(super) fn probable() -> Hsla {
    rgb(0xe0a11b).into()
}

pub(super) fn reviewer() -> Hsla {
    rgb(0x2a78d6).into()
}

pub(super) fn weak() -> Hsla {
    rgb(0x9c998f).into()
}

pub(super) fn leak() -> Hsla {
    rgb(0xe5484d).into()
}

pub(super) fn flagged() -> Hsla {
    rgb(0xc8761c).into()
}

pub(super) fn of(kind: BoxKind) -> Hsla {
    match kind {
        BoxKind::Confirmed => confirmed(),
        BoxKind::Probable => probable(),
        BoxKind::Reviewer => reviewer(),
    }
}
