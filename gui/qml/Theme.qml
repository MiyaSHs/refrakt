// SPDX-License-Identifier: MIT-0
// Design tokens: colours from the system palette (follows dark/light live),
// a 4 px spacing grid and font sizes relative to the system font.
pragma Singleton
import QtQuick

QtObject {
    id: t
    readonly property SystemPalette pal: SystemPalette { colorGroup: SystemPalette.Active }
    readonly property SystemPalette palDisabled: SystemPalette { colorGroup: SystemPalette.Disabled }
    readonly property bool dark: pal.window.hslLightness < 0.5

    // surfaces
    readonly property color window: pal.window
    readonly property color card: dark ? Qt.lighter(pal.window, 1.18) : Qt.lighter(pal.window, 1.04)
    readonly property color cardHover: dark ? Qt.lighter(pal.window, 1.32) : Qt.darker(pal.window, 1.03)
    readonly property color strip: dark ? Qt.darker(pal.window, 1.25) : Qt.darker(pal.window, 1.04)
    readonly property color border: Qt.rgba(pal.windowText.r, pal.windowText.g, pal.windowText.b, dark ? 0.14 : 0.16)
    readonly property color text: pal.windowText
    readonly property color subtext: Qt.rgba(pal.windowText.r, pal.windowText.g, pal.windowText.b, 0.68)
    readonly property color faint: Qt.rgba(pal.windowText.r, pal.windowText.g, pal.windowText.b, 0.45)
    readonly property color accent: pal.highlight
    readonly property color accentText: pal.highlightedText
    readonly property color accentSoft: Qt.rgba(pal.highlight.r, pal.highlight.g, pal.highlight.b, dark ? 0.22 : 0.14)

    // states (readable on both dark and light)
    readonly property color ok: dark ? "#3ddc84" : "#1e8e3e"
    readonly property color warn: dark ? "#f6c344" : "#a86400"
    readonly property color err: dark ? "#ff6b6b" : "#c62828"
    function soft(c) { return Qt.rgba(c.r, c.g, c.b, dark ? 0.16 : 0.10) }

    // spacing / shape
    readonly property int s1: 4
    readonly property int s2: 8
    readonly property int s3: 12
    readonly property int s4: 16
    readonly property int s6: 24
    readonly property int radius: 8

    // type (point sizes relative to the system font; never below 0.9x)
    readonly property real base: Qt.application.font.pointSize > 0 ? Qt.application.font.pointSize : 10
    readonly property real fCaption: base * 0.9
    readonly property real fBody: base
    readonly property real fTitle: base * 1.15
    readonly property real fHeading: base * 1.35
    readonly property real fHero: base * 1.7
}
