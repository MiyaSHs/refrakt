// SPDX-License-Identifier: MIT-0
// Small rounded label ("Inject", "Proton", "⚠ anti-cheat").
import QtQuick
import QtQuick.Controls

Rectangle {
    id: chip
    property alias text: label.text
    property color tint: Theme.subtext
    property bool strong: false
    signal clicked()
    radius: height / 2
    color: strong ? tint : Theme.soft(tint)
    border.color: Qt.rgba(tint.r, tint.g, tint.b, 0.45)
    border.width: strong ? 0 : 1
    implicitHeight: label.implicitHeight + 6
    implicitWidth: label.implicitWidth + 16

    Label {
        id: label
        anchors.centerIn: parent
        font.pointSize: Theme.fCaption
        color: chip.strong ? Theme.accentText : (Theme.dark ? Qt.lighter(chip.tint, 1.1) : chip.tint)
    }
    MouseArea {
        anchors.fill: parent
        enabled: chip.enabled
        cursorShape: Qt.PointingHandCursor
        visible: chip.clickable
        onClicked: chip.clicked()
    }
    property bool clickable: false
}
