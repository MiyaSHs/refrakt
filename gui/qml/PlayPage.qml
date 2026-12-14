// SPDX-License-Identifier: MIT-0
// Play: the game list (left / full width) and one game's page (right / pushed).
import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts

Item {
    id: page
    signal editLook()
    property string currentId: ""
    readonly property bool wide: width >= 820
    property string filter: ""

    function openGame(id) { currentId = id }

    readonly property var shown: {
        const f = filter.trim().toLowerCase()
        const list = rk.games || []
        return f === "" ? list : list.filter(g => (g.name || "").toLowerCase().indexOf(f) >= 0)
    }
    function sourceTitle(s) {
        return ({steam: "Steam", lutris: "Lutris", heroic: "Heroic", flatpak: "Flatpak",
                 desktop: "Installed app", custom: "Added by you"})[s] || s
    }
    function apiTitle(a) {
        return ({dx9: "DirectX 9", dx11: "DirectX 11", dx12: "DirectX 12", vulkan: "Vulkan", opengl: "OpenGL"})[a] || ""
    }
    function subtitle(g) {
        const parts = [sourceTitle(g.source)]
        if (g.runtime === "proton") parts.push("Proton")
        else if (g.runtime === "wine") parts.push("Wine")
        else if (g.runtime === "native" && g.source !== "flatpak") parts.push("Native")
        const a = apiTitle(g.api)
        if (a) parts.push(a)
        return parts.join(" · ")
    }

    FolderDialog {
        id: folderDialog
        title: "Choose the game's folder"
        onAccepted: rk.addGame(selectedFolder.toString())
    }
    FileDialog {
        id: exeDialog
        title: "Choose the game's executable"
        nameFilters: ["Games (*.exe *.x86_64 *.x86 *.sh *.AppImage)", "All files (*)"]
        onAccepted: rk.addGame(selectedFile.toString())
    }
    Connections {
        target: rk
        function onGameAdded(id) { page.currentId = id }
    }

    // ---- list ---------------------------------------------------------------
    ColumnLayout {
        id: listPane
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        anchors.left: parent.left
        width: page.wide ? 380 : parent.width
        visible: page.wide || page.currentId === ""
        spacing: Theme.s2

        RowLayout {
            Layout.fillWidth: true
            Layout.leftMargin: Theme.s4
            Layout.rightMargin: Theme.s4
            Layout.topMargin: Theme.s3
            spacing: Theme.s2
            TextField {
                id: search
                Layout.fillWidth: true
                placeholderText: "Search games…"
                onTextChanged: page.filter = text
                Accessible.name: "Search games"
            }
            ToolButton {
                icon.name: "view-refresh"
                text: icon.name === "" ? "⟳" : ""
                display: AbstractButton.IconOnly
                enabled: !rk.gamesLoading
                onClicked: rk.refreshGames()
                ToolTip.visible: hovered
                ToolTip.text: "Look for games again"
                Accessible.name: "Refresh game list"
            }
        }
        Button {
            id: addBtn
            Layout.fillWidth: true
            Layout.leftMargin: Theme.s4
            Layout.rightMargin: Theme.s4
            text: "Add game from folder…"
            icon.name: "list-add"
            flat: false
            onClicked: addMenu.popup(addBtn, 0, addBtn.height)
            Menu {
                id: addMenu
                MenuItem { text: "Choose the game's folder…"; onTriggered: folderDialog.open() }
                MenuItem { text: "Choose the game's executable…"; onTriggered: exeDialog.open() }
            }
        }
        InlineMessage {
            Layout.leftMargin: Theme.s4
            Layout.rightMargin: Theme.s4
            visible: rk.gamesError !== ""
            kind: "error"
            title: "Couldn't list your games"
            text: rk.gamesError
            Button { text: "Try again"; onClicked: rk.refreshGames() }
        }
        Label {
            Layout.leftMargin: Theme.s4
            visible: rk.gamesLoading && page.shown.length > 0
            text: "Updating the list…"
            color: Theme.faint
            font.pointSize: Theme.fCaption
        }

        ListView {
            id: list
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            model: page.shown
            spacing: 2
            ScrollBar.vertical: ScrollBar {}
            delegate: ItemDelegate {
                id: del
                required property var modelData
                width: ListView.view.width
                height: 76
                highlighted: page.currentId === modelData.id
                onClicked: page.currentId = modelData.id
                Accessible.name: modelData.name
                background: Rectangle {
                    color: del.highlighted ? Theme.accentSoft : del.hovered ? Theme.cardHover : "transparent"
                    radius: Theme.radius
                    anchors.fill: parent
                    anchors.leftMargin: Theme.s2
                    anchors.rightMargin: Theme.s2
                }
                leftPadding: Theme.s4
                rightPadding: Theme.s4
                topPadding: Theme.s1
                bottomPadding: Theme.s1
                contentItem: RowLayout {
                    spacing: Theme.s3
                    GameArt {
                        game: del.modelData
                        kind: "art"
                        Layout.preferredWidth: 42
                        Layout.preferredHeight: 60
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 2
                        Label {
                            Layout.fillWidth: true
                            text: del.modelData.name
                            font.bold: true
                            elide: Text.ElideRight
                        }
                        Label {
                            Layout.fillWidth: true
                            text: page.subtitle(del.modelData)
                            color: Theme.subtext
                            font.pointSize: Theme.fCaption
                            elide: Text.ElideRight
                        }
                        Row {
                            spacing: Theme.s1
                            Chip {
                                text: del.modelData.mode === "inject" ? "Inject" : "Overlay"
                                tint: del.modelData.mode === "inject" ? Theme.accent : Theme.subtext
                            }
                            Chip {
                                visible: del.modelData.inject && !del.modelData.inject.allowed
                                text: (del.modelData.inject && del.modelData.inject.anticheat
                                       && del.modelData.inject.anticheat.length) ? "⚠ anti-cheat" : "⚠ no injection"
                                tint: Theme.warn
                            }
                        }
                    }
                    Label { text: "›"; color: Theme.faint; font.pointSize: Theme.fHeading; visible: !page.wide }
                }
            }

            EmptyState {
                anchors.centerIn: parent
                width: parent.width - 2 * Theme.s6
                visible: list.count === 0
                busy: rk.gamesLoading && (rk.games || []).length === 0
                icon: page.filter !== "" ? "🔍" : "🎮"
                title: busy ? "Looking for games…"
                     : page.filter !== "" ? "No game matches “" + page.filter + "”"
                     : "No games found"
                text: busy ? "Checking Steam, Lutris, Heroic and Flatpak."
                     : page.filter !== "" ? "Check the spelling, or add the game from its folder."
                     : !rk.cliFound ? "The <b>refrakt</b> command is missing. Run <b>refrakt install</b> from the source folder."
                     : "refrakt looks in Steam, Lutris, Heroic and Flatpak. Add any other game with <b>Add game from folder…</b>"
                Button {
                    visible: !parent.busy
                    text: "Add game from folder…"
                    icon.name: "list-add"
                    onClicked: folderDialog.open()
                }
            }
        }
    }

    Rectangle {
        visible: page.wide
        anchors.left: listPane.right
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        width: 1
        color: Theme.border
    }

    // ---- detail -------------------------------------------------------------
    Item {
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        anchors.right: parent.right
        anchors.left: page.wide ? listPane.right : parent.left
        anchors.leftMargin: page.wide ? 1 : 0
        visible: page.currentId !== "" || page.wide

        GamePage {
            anchors.fill: parent
            visible: page.currentId !== ""
            gameId: page.currentId
            showBack: !page.wide
            subtitle: { rk.games; return page.currentId !== "" ? page.subtitle(rk.game(page.currentId)) : "" }
            onBack: page.currentId = ""
            onEditLook: page.editLook()
        }
        EmptyState {
            visible: page.currentId === ""
            anchors.centerIn: parent
            width: Math.min(parent.width - 2 * Theme.s6, 420)
            icon: "▶"
            title: "Pick a game"
            text: "Choose a game on the left, pick how refrakt hooks in, then press Play."
        }
    }
}
