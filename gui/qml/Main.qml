// SPDX-License-Identifier: MIT-0
// refrakt-panel v2: Play | Look | Settings, with the status strip at the bottom.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ApplicationWindow {
    id: win
    property bool overlay: true
    property string startPage: ""
    property string startGame: ""
    property string startEffect: ""     // --effect: open this effect's settings (tests)
    property bool startOpenAll: false   // --open-all: every settings section open
    visible: false
    title: "refrakt"
    color: Theme.window
    minimumWidth: 480
    minimumHeight: 560
    font.pointSize: Theme.fBody

    function showToast(text, error) {
        toast.text = text
        toast.error = error
        toast.opacity = 1
        toastTimer.restart()
    }
    function goTo(page) {
        const i = ["play", "look", "settings"].indexOf(page)
        if (i >= 0) tabs.currentIndex = i
    }
    // called by --selftest before the screenshot
    function selftestReady() {
        if (startGame !== "") rk.setFocusGame(startGame)
        if (startPage === "game" || (startGame !== "" && startPage !== "look")) {
            goTo("play")
            const id = startGame !== "" ? startGame : (rk.games.length ? rk.games[0].id : "")
            if (id !== "") playPage.openGame(id)
        } else if (startPage === "add") {
            goTo("look")
            lookPage.openPicker()
        } else if (startPage === "save") {
            goTo("look")
            lookPage.openSave()
        } else if (startPage === "options") {
            goTo("look")
            lookPage.openOptions(rk.currentPreset)
        } else if (startPage === "effects" || startEffect !== "") {
            goTo("look")
            if (startEffect !== "") lookPage.showSettings(startEffect, startOpenAll)
            else lookPage.expandFirst()
        } else {
            goTo(startPage)
        }
    }
    Component.onCompleted: {
        if (startPage !== "") selftestReady()
    }

    Connections {
        target: rk
        function onToast(text, error) { win.showToast(text, error) }
    }
    Shortcut {
        sequences: ["Escape", "Home"]
        enabled: win.overlay
        onActivated: rk.close()
    }
    Shortcut { sequence: "Ctrl+1"; onActivated: win.goTo("play") }
    Shortcut { sequence: "Ctrl+2"; onActivated: win.goTo("look") }
    Shortcut { sequence: "Ctrl+3"; onActivated: win.goTo("settings") }

    header: Rectangle {
        color: Theme.window
        implicitHeight: headCol.implicitHeight
        ColumnLayout {
            id: headCol
            anchors.left: parent.left
            anchors.right: parent.right
            spacing: 0
            RowLayout {
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s2
                Layout.topMargin: Theme.s3
                spacing: Theme.s2
                Rectangle {
                    width: 22; height: 22; radius: 6
                    gradient: Gradient {
                        orientation: Gradient.Horizontal
                        GradientStop { position: 0; color: "#3daee9" }
                        GradientStop { position: 1; color: "#9b59d0" }
                    }
                    Label { anchors.centerIn: parent; text: "r"; color: "white"; font.bold: true }
                }
                Label {
                    text: "refrakt"
                    font.pointSize: Theme.fHeading
                    font.bold: true
                }
                Item { Layout.fillWidth: true }
                ToolButton {
                    visible: win.overlay
                    icon.name: "window-close"
                    text: icon.name === "" ? "✕" : ""
                    display: AbstractButton.IconOnly
                    onClicked: rk.close()
                    ToolTip.visible: hovered
                    ToolTip.text: "Close (Esc or Home)"
                    Accessible.name: "Close"
                }
            }
            TabBar {
                id: tabs
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s2
                Layout.rightMargin: Theme.s2
                Layout.topMargin: Theme.s2
                background: Item {}
                NavTab { text: "Play"; glyph: "▶" }
                NavTab { text: "Look"; glyph: "◐" }
                NavTab { text: "Settings"; glyph: "⚙" }
            }
            Rectangle { Layout.fillWidth: true; height: 1; color: Theme.border }
        }
    }

    StackLayout {
        id: stack
        anchors.fill: parent
        currentIndex: tabs.currentIndex
        PlayPage {
            id: playPage
            onEditLook: win.goTo("look")
        }
        LookPage { id: lookPage; objectName: "lookPage" }
        SettingsPage { id: settingsPage; objectName: "settingsPage"; active: stack.currentIndex === 2 }
    }

    footer: StatusStrip {
        onOpenPlay: win.goTo("play")
        onOpenSettings: win.goTo("settings")
    }

    // modern underline tab (style-independent)
    component NavTab: TabButton {
        id: nt
        property string glyph
        width: implicitWidth
        leftPadding: Theme.s3
        rightPadding: Theme.s3
        topPadding: Theme.s2
        bottomPadding: Theme.s2
        contentItem: Row {
            spacing: Theme.s2
            Label {
                text: nt.glyph
                color: nt.checked ? Theme.accent : Theme.subtext
                anchors.verticalCenter: parent.verticalCenter
            }
            Label {
                text: nt.text
                font.bold: nt.checked
                font.pointSize: Theme.fTitle
                color: nt.checked ? Theme.text : Theme.subtext
                anchors.verticalCenter: parent.verticalCenter
            }
        }
        background: Item {
            Rectangle {
                anchors.fill: parent
                anchors.margins: 2
                radius: 6
                color: nt.hovered && !nt.checked ? Theme.cardHover : "transparent"
            }
            Rectangle {
                anchors.bottom: parent.bottom
                anchors.horizontalCenter: parent.horizontalCenter
                width: parent.width - 2 * Theme.s2
                height: 3
                radius: 1.5
                color: Theme.accent
                visible: nt.checked
            }
        }
    }

    // Overlay resize grip on the left edge (the overlay is anchored top-right;
    // the size is remembered by refrakt-panel, not in refrakt.ini).
    MouseArea {
        objectName: "resizeGrip"
        visible: win.overlay
        z: 95
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        width: 6
        cursorShape: Qt.SizeHorCursor
        hoverEnabled: true
        property real startX: 0
        property int startW: 0
        onPressed: (m) => { startX = mapToGlobal(m.x, 0).x; startW = win.width }
        onPositionChanged: (m) => {
            if (!pressed) return
            const dx = startX - mapToGlobal(m.x, 0).x
            const maxW = win.screen ? win.screen.desktopAvailableWidth - 48 : 2000
            win.width = Math.max(win.minimumWidth, Math.min(maxW, Math.round(startW + dx)))
        }
        Rectangle {
            anchors.fill: parent
            color: Theme.accent
            opacity: parent.pressed ? 0.6 : parent.containsMouse ? 0.3 : 0
        }
    }

    // toast
    Rectangle {
        id: toast
        property alias text: toastLabel.text
        property bool error: false
        z: 100
        opacity: 0
        visible: opacity > 0
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: parent.bottom
        anchors.bottomMargin: Theme.s4
        width: Math.min(parent.width - 2 * Theme.s6, toastLabel.implicitWidth + 2 * Theme.s4)
        height: toastLabel.implicitHeight + 2 * Theme.s3
        radius: height / 2
        color: error ? Theme.err : (Theme.dark ? "#f0f0f0" : "#2b2e31")
        Behavior on opacity { NumberAnimation { duration: 180 } }
        Label {
            id: toastLabel
            anchors.fill: parent
            anchors.leftMargin: Theme.s4
            anchors.rightMargin: Theme.s4
            verticalAlignment: Text.AlignVCenter
            horizontalAlignment: Text.AlignHCenter
            elide: Text.ElideRight
            color: toast.error ? "white" : (Theme.dark ? "#1b1d1f" : "#f5f5f5")
        }
        Timer {
            id: toastTimer
            interval: toast.error ? 6000 : 2500
            onTriggered: toast.opacity = 0
        }
        MouseArea { anchors.fill: parent; onClicked: toast.opacity = 0 }
    }

    // busy overlay line for long CLI jobs (import, shader update, add game)
    Rectangle {
        z: 90
        visible: rk.busyText !== ""
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        height: busyRow.implicitHeight + Theme.s2 * 2
        color: Theme.accentSoft
        RowLayout {
            id: busyRow
            anchors.fill: parent
            anchors.margins: Theme.s2
            BusyIndicator { implicitWidth: 24; implicitHeight: 24; running: parent.visible }
            Label { text: rk.busyText; Layout.fillWidth: true; elide: Text.ElideRight }
        }
    }
}
