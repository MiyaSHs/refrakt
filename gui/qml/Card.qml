// SPDX-License-Identifier: MIT-0
// Rounded surface with a hairline border; children go into a padded column.
import QtQuick
import QtQuick.Layouts

Rectangle {
    id: card
    default property alias content: col.data
    property alias spacing: col.spacing
    property int padding: Theme.s4
    property bool highlighted: false
    color: highlighted ? Theme.accentSoft : Theme.card
    radius: Theme.radius
    border.color: highlighted ? Theme.accent : Theme.border
    border.width: 1
    implicitHeight: col.implicitHeight + 2 * padding
    implicitWidth: col.implicitWidth + 2 * padding

    ColumnLayout {
        id: col
        anchors.fill: parent
        anchors.margins: card.padding
        spacing: Theme.s2
    }
}
