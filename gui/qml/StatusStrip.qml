// SPDX-License-Identifier: MIT-0
// Always-visible bottom strip: what is running, how fast, depth health, and
// the quick controls (look, latency, on/off).
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: strip
    signal openPlay()
    signal openSettings()
    property bool showWarnings: false
    color: Theme.strip
    implicitHeight: col.implicitHeight + 2 * Theme.s3

    Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: Theme.border }

    ColumnLayout {
        id: col
        anchors.fill: parent
        anchors.margins: Theme.s3
        anchors.leftMargin: Theme.s4
        anchors.rightMargin: Theme.s4
        spacing: Theme.s2

        // line 1: game + mode | fps + frame time
        RowLayout {
            Layout.fillWidth: true
            spacing: Theme.s2
            Rectangle {
                width: 10; height: 10; radius: 5
                color: !rk.live ? Theme.faint : rk.bypassed || !rk.enabled ? Theme.warn : Theme.ok
                Accessible.name: rk.live ? "running" : "no game running"
            }
            Label {
                Layout.fillWidth: true
                text: rk.live ? rk.gameName : "No game running"
                font.bold: rk.live
                color: rk.live ? Theme.text : Theme.subtext
                elide: Text.ElideRight
            }
            Chip {
                visible: rk.live && rk.modeTitle !== ""
                text: rk.modeTitle
                tint: rk.modeTitle === "Inject" ? Theme.accent : Theme.subtext
            }
            Label {
                visible: rk.live
                text: Math.round(rk.fps) + " fps"
                font.pointSize: Theme.fTitle
                font.bold: true
                font.features: { "tnum": 1 }
            }
            Label {
                visible: rk.live
                text: rk.frameMs.toFixed(1) + " ms"
                color: Theme.subtext
                font.features: { "tnum": 1 }
            }
        }

        // line 2: depth, motion, effect cost, p99 (live); wraps on the narrow overlay
        Flow {
            Layout.fillWidth: true
            spacing: Theme.s3
            visible: rk.live
            Label {
                objectName: "depthStatus"
                text: "Depth: " + rk.depthSource + (rk.depthOk ? "  ✓" : "  ⚠")
                color: rk.depthOk ? Theme.subtext : Theme.warn
                font.pointSize: Theme.fCaption
                ToolTip.visible: dma.containsMouse
                ToolTip.text: rk.depthDetail
                MouseArea { id: dma; anchors.fill: parent; hoverEnabled: true }
            }
            Label {
                objectName: "motionStatus"
                text: "Motion: " + rk.motionSource + (rk.motionOk ? "" : "  ⚠")
                color: rk.motionOk ? Theme.subtext : Theme.warn
                font.pointSize: Theme.fCaption
                ToolTip.visible: mma.containsMouse
                ToolTip.text: rk.motionDetail
                MouseArea { id: mma; anchors.fill: parent; hoverEnabled: true }
            }
            Label {
                text: "Effects " + rk.gpuMs.toFixed(1) + " ms"
                color: Theme.subtext
                font.pointSize: Theme.fCaption
            }
            Label {
                text: "p99 " + rk.p99Ms.toFixed(1) + " ms"
                color: Theme.subtext
                font.pointSize: Theme.fCaption
            }
            Label {
                text: rk.resolution
                color: Theme.faint
                font.pointSize: Theme.fCaption
            }
        }
        Label {
            visible: !rk.live
            Layout.fillWidth: true
            wrapMode: Text.WordWrap
            text: "Pick a game in <a href=\"play\">Play</a>. Changes here apply instantly while a game runs."
            textFormat: Text.StyledText
            linkColor: Theme.accent
            color: Theme.faint
            font.pointSize: Theme.fCaption
            onLinkActivated: strip.openPlay()
        }
        Label {
            visible: rk.live && !rk.depthOk
            Layout.fillWidth: true
            wrapMode: Text.WordWrap
            text: rk.depthDetail
            color: Theme.warn
            font.pointSize: Theme.fCaption
        }
        Label {
            visible: rk.live && !rk.motionOk
            Layout.fillWidth: true
            wrapMode: Text.WordWrap
            text: rk.motionDetail
            color: Theme.warn
            font.pointSize: Theme.fCaption
        }

        // warnings (collapsed)
        Chip {
            visible: rk.warnings.length > 0
            clickable: true
            text: "⚠ " + rk.warnings.length + (rk.warnings.length === 1 ? " warning" : " warnings") + (strip.showWarnings ? "  ▴" : "  ▾")
            tint: Theme.warn
            onClicked: strip.showWarnings = !strip.showWarnings
        }
        Repeater {
            model: strip.showWarnings ? rk.warnings : []
            delegate: Label {
                required property string modelData
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                text: "• " + modelData
                color: Theme.warn
                font.pointSize: Theme.fCaption
            }
        }

        // line 3: quick controls
        RowLayout {
            Layout.fillWidth: true
            spacing: Theme.s2
            PresetPicker {
                Layout.fillWidth: true
                Layout.minimumWidth: 120
                compact: true
                current: rk.currentPreset
                onPicked: (name) => rk.applyPreset(name)
            }
            ComboBox {
                id: latBox
                Layout.preferredWidth: 150
                model: ["Latency: off", "Cap " + rk.capFps + " fps", "Lowest latency", "Latency: auto"]
                currentIndex: rk.latencyChoice
                displayText: rk.latencyLabel
                onActivated: (i) => rk.setLatency(i, rk.capFps, rk.leadUs, rk.smoothMotion)
                Accessible.name: "Latency mode"
                ToolTip.visible: hovered
                ToolTip.text: "Frame pacing. More options in Settings."
            }
            Switch {
                id: onSwitch
                text: checked ? "On" : "Off"
                checked: rk.enabled
                onToggled: rk.enabled = checked
                Accessible.name: "refrakt on or off"
                ToolTip.visible: hovered
                ToolTip.text: "Turn all effects on or off (the game keeps running)"
            }
        }
    }
}
