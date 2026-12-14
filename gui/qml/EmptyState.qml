// SPDX-License-Identifier: MIT-0
// Centered "nothing here yet" / "something went wrong" message with an action.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ColumnLayout {
    id: es
    property string icon: ""
    property string title: ""
    property string text: ""
    property bool busy: false
    default property alias actions: actionRow.data
    spacing: Theme.s3

    BusyIndicator {
        Layout.alignment: Qt.AlignHCenter
        visible: es.busy
        running: es.busy
    }
    Label {
        Layout.alignment: Qt.AlignHCenter
        visible: !es.busy && es.icon !== ""
        text: es.icon
        font.pointSize: Theme.base * 2.6
        color: Theme.faint
    }
    Label {
        Layout.fillWidth: true
        horizontalAlignment: Text.AlignHCenter
        text: es.title
        font.pointSize: Theme.fTitle
        font.bold: true
        wrapMode: Text.WordWrap
    }
    Label {
        Layout.fillWidth: true
        Layout.maximumWidth: 420
        Layout.alignment: Qt.AlignHCenter
        horizontalAlignment: Text.AlignHCenter
        visible: es.text !== ""
        text: es.text
        color: Theme.subtext
        wrapMode: Text.WordWrap
        textFormat: Text.StyledText
    }
    RowLayout {
        id: actionRow
        Layout.alignment: Qt.AlignHCenter
        spacing: Theme.s2
    }
}
