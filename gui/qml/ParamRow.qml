// SPDX-License-Identifier: MIT-0
// One setting in the settings pane: full name, value with unit, reset; the
// slider (or switch) with its range; a plain-language line; the longer help
// on hover / keyboard focus (tooltip) or with the ? button (inline, for
// keyboard and gamepad). Nothing is elided: every text wraps.
// `p` is one entry of rk.params(effect).
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: pr
    property var p: ({})
    property string effect: ""
    property real value: 0          // current value (pane keeps it in sync with refrakt.ini)
    onValueChanged: sync()
    Component.onCompleted: sync()
    // set imperatively: a moved slider has lost its binding, and a reset or a
    // hot reload of refrakt.ini must still move it
    function sync() {
        if (!sl.pressed && Math.abs(sl.value - value) > 1e-9) sl.value = value
        if (sw.checked !== (value >= 0.5)) sw.checked = value >= 0.5
        const ci = Math.round(value - (p.min || 0))
        if (isChoice && cb.currentIndex !== ci) cb.currentIndex = ci
    }

    readonly property real dispScale: p.scale > 0 ? p.scale : 1
    readonly property string unit: p.unit || ""
    readonly property bool hasHelp: (p.help || "") !== ""
    readonly property var choices: p.choices || []
    readonly property bool isChoice: !p.isBool && choices.length > 0
    // "" or why this setting does nothing here (sharpen's depth start without AI depth)
    readonly property string unavailable: p.unavailable || ""
    readonly property bool focusedInside: (sl.activeFocus || sw.activeFocus || cb.activeFocus || resetBtn.activeFocus || helpBtn.activeFocus)
    property bool showHelp: false
    readonly property real cur: p.isBool ? (sw.checked ? 1 : 0) : sl.value
    readonly property bool isDefault: p.isBool ? (sw.checked === (p.def >= 0.5)) : Math.abs(sl.value - p.def) <= p.step / 2

    function choiceName(v) {
        const i = Math.round(v - (p.min || 0))
        return i >= 0 && i < choices.length ? choices[i] : rk.formatValue(v, 1)
    }
    function fmt(v) {
        if (pr.isChoice) return choiceName(v)
        const s = rk.formatValue(v * pr.dispScale, p.step * pr.dispScale)
        if (pr.unit === "") return s
        return s + (pr.unit === "%" || pr.unit === "°" || pr.unit === "x" ? "" : " ") + pr.unit
    }
    function fmtBool(v) { return v >= 0.5 ? "On" : "Off" }

    objectName: "param_" + (p.key || "")
    radius: Theme.radius
    color: hov.hovered || pr.focusedInside ? Theme.cardHover : "transparent"
    implicitHeight: col.implicitHeight + 2 * Theme.s2

    HoverHandler { id: hov }

    ToolTip {
        id: tip
        visible: pr.hasHelp && !pr.showHelp && (hov.hovered || sl.activeFocus || sw.activeFocus || cb.activeFocus)
        delay: hov.hovered ? 600 : 200
        timeout: -1
        y: pr.height + 2
        x: Theme.s2
        width: Math.min(pr.width - 2 * Theme.s2, 520)
        contentItem: Label {
            text: pr.p.help || ""
            wrapMode: Text.WordWrap
            color: Theme.text
        }
        background: Rectangle { color: Theme.card; border.color: Theme.border; radius: 4 }
    }

    ColumnLayout {
        id: col
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: Theme.s2
        spacing: Theme.s1

        // name · value · ? · reset
        RowLayout {
            Layout.fillWidth: true
            spacing: Theme.s2
            Label {
                objectName: "paramLabel"
                Layout.fillWidth: true
                text: pr.p.label || pr.p.key || ""
                wrapMode: Text.WordWrap
                font.bold: !pr.isDefault
                color: Theme.text
            }
            Label {
                objectName: "paramValue"
                text: pr.p.isBool ? pr.fmtBool(pr.cur) : pr.fmt(pr.cur)
                font.features: { "tnum": 1 }
                font.bold: true
                color: pr.isDefault ? Theme.text : Theme.accent
                horizontalAlignment: Text.AlignRight
                Layout.minimumWidth: implicitWidth
            }
            ToolButton {
                id: helpBtn
                visible: pr.hasHelp
                text: "?"
                checkable: true
                checked: pr.showHelp
                onToggled: pr.showHelp = checked
                implicitWidth: implicitHeight
                Accessible.name: (pr.showHelp ? "Hide help for " : "Show help for ") + (pr.p.label || "")
                ToolTip.visible: hovered && !tip.visible
                ToolTip.text: pr.showHelp ? "Hide the explanation" : "Explain this setting"
            }
            ToolButton {
                id: resetBtn
                objectName: "paramReset"
                text: "↺"
                enabled: !pr.isDefault
                implicitWidth: implicitHeight
                onClicked: rk.resetParam(pr.effect, pr.p.key)
                ToolTip.visible: hovered
                ToolTip.text: "Back to the default (" + (pr.p.isBool ? pr.fmtBool(pr.p.def) : pr.fmt(pr.p.def)) + ")"
                Accessible.name: "Reset " + (pr.p.label || "") + " to default"
            }
        }

        // control + range
        RowLayout {
            Layout.fillWidth: true
            spacing: Theme.s2
            Slider {
                id: sl
                objectName: "paramSlider"
                enabled: pr.unavailable === ""
                visible: !pr.p.isBool && !pr.isChoice
                Layout.fillWidth: true
                from: pr.p.min
                to: pr.p.max
                stepSize: pr.p.step
                snapMode: Slider.SnapAlways
                onMoved: rk.setParam(pr.effect, pr.p.key, value)
                Accessible.name: pr.p.label || ""
                Accessible.description: pr.p.desc || ""
            }
            Switch {
                id: sw
                objectName: "paramSwitch"
                enabled: pr.unavailable === ""
                visible: pr.p.isBool === true
                text: checked ? "On" : "Off"
                onToggled: rk.setParam(pr.effect, pr.p.key, checked ? 1 : 0)
                Accessible.name: pr.p.label || ""
                Accessible.description: pr.p.desc || ""
            }
            ComboBox {
                id: cb
                objectName: "paramChoice"
                enabled: pr.unavailable === ""
                visible: pr.isChoice
                model: pr.choices
                Layout.fillWidth: true
                Layout.maximumWidth: 420
                onActivated: (i) => { sl.value = pr.p.min + i; rk.setParam(pr.effect, pr.p.key, pr.p.min + i) }
                Accessible.name: pr.p.label || ""
                Accessible.description: pr.p.desc || ""
            }
            Item { visible: pr.p.isBool === true || pr.isChoice; Layout.fillWidth: true }
            Label {
                objectName: "paramRange"
                visible: !pr.p.isBool && !pr.isChoice
                text: pr.fmt(pr.p.min) + " – " + pr.fmt(pr.p.max)
                color: Theme.faint
                font.pointSize: Theme.fCaption
                font.features: { "tnum": 1 }
                Layout.minimumWidth: implicitWidth
            }
        }

        Label {
            objectName: "paramDesc"
            Layout.fillWidth: true
            visible: text !== ""
            text: (pr.p.desc || "")
                  + ((pr.p.desc || "") !== "" ? " · " : "")
                  + "default " + (pr.p.isBool ? pr.fmtBool(pr.p.def) : pr.fmt(pr.p.def))
            wrapMode: Text.WordWrap
            color: Theme.subtext
            font.pointSize: Theme.fCaption
        }
        Label {
            objectName: "paramUnavailable"
            Layout.fillWidth: true
            visible: pr.unavailable !== ""
            text: pr.unavailable
            wrapMode: Text.WordWrap
            color: Theme.warn
            font.pointSize: Theme.fCaption
        }
        Label {
            objectName: "paramHelp"
            Layout.fillWidth: true
            visible: pr.showHelp && pr.hasHelp
            text: pr.p.help || ""
            wrapMode: Text.WordWrap
            color: Theme.text
            font.pointSize: Theme.fCaption
            leftPadding: Theme.s2
            Rectangle { width: 2; height: parent.height; color: Theme.accent; radius: 1 }
        }
    }
}
