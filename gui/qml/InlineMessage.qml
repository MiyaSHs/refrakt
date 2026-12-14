// SPDX-License-Identifier: MIT-0
// Coloured message box for warnings, refusals and errors (plain language).
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: msg
    property string kind: "info"   // info | ok | warn | error
    property alias text: body.text
    property string title: ""
    default property alias actions: actionRow.data
    readonly property color tint: kind === "error" ? Theme.err : kind === "warn" ? Theme.warn
                                  : kind === "ok" ? Theme.ok : Theme.accent
    radius: Theme.radius
    color: Theme.soft(tint)
    border.color: Qt.rgba(tint.r, tint.g, tint.b, 0.5)
    border.width: 1
    implicitHeight: lay.implicitHeight + 2 * Theme.s3
    Layout.fillWidth: true

    RowLayout {
        id: lay
        anchors.fill: parent
        anchors.margins: Theme.s3
        spacing: Theme.s3
        Label {
            Layout.alignment: Qt.AlignTop
            text: msg.kind === "error" ? "⛔" : msg.kind === "warn" ? "⚠" : msg.kind === "ok" ? "✓" : "ℹ"
            color: msg.tint
            font.pointSize: Theme.fTitle
        }
        ColumnLayout {
            Layout.fillWidth: true
            spacing: Theme.s1
            Label {
                visible: msg.title !== ""
                text: msg.title
                font.bold: true
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
            }
            Label {
                id: body
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                textFormat: Text.StyledText
                color: Theme.text
                onLinkActivated: (l) => rk.openUrl(l)
            }
            RowLayout {
                id: actionRow
                visible: children.length > 0
                spacing: Theme.s2
            }
        }
    }
}
