// SPDX-License-Identifier: MIT-0
// One game: 1 how refrakt hooks in, 2 play. (Looks and effects live in the Look tab.)
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: gp
    property string gameId: ""
    property bool showBack: true
    property string subtitle: ""
    signal back()
    signal editLook()

    readonly property var game: { rk.games; return rk.game(gameId) }
    onGameIdChanged: rk.setFocusGame(gameId)   // the Look tab shows this game's hints
    Component.onCompleted: if (gameId !== "") rk.setFocusGame(gameId)
    readonly property var inj: game.inject || ({allowed: true, reason: "", anticheat: []})
    readonly property bool injectOk: inj.allowed !== false && game.inject_supported !== false
    readonly property bool isSteam: game.launch_kind === "steam"
    readonly property bool needsSetup: isSteam && !game.steam_ready
    readonly property string launchString: {
        const base = game.launch_options || "refrakt play -- %command%"
        const cur = (game.launch_options_current || "").trim()
        if (cur === "" || cur.indexOf("refrakt") >= 0) return base
        if (cur.indexOf("%command%") >= 0) return cur.replace("%command%", base)
        return base + " " + cur
    }

    ScrollView {
        id: sv
        anchors.fill: parent
        contentWidth: availableWidth
        clip: true

        ColumnLayout {
            width: sv.availableWidth
            spacing: Theme.s4

            // hero
            Item {
                Layout.fillWidth: true
                Layout.preferredHeight: Math.round(Math.min(220, Math.max(140, width * 0.34)))
                GameArt {
                    anchors.fill: parent
                    radius: 0
                    game: gp.game
                    kind: "hero"
                }
                Rectangle {
                    anchors.fill: parent
                    gradient: Gradient {
                        GradientStop { position: 0.35; color: "transparent" }
                        GradientStop { position: 1.0; color: Qt.rgba(0, 0, 0, 0.78) }
                    }
                }
                Button {
                    visible: gp.showBack
                    anchors.left: parent.left
                    anchors.top: parent.top
                    anchors.margins: Theme.s2
                    text: "Back"
                    icon.name: "go-previous"
                    onClicked: gp.back()
                }
                ColumnLayout {
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    anchors.margins: Theme.s4
                    spacing: 2
                    Label {
                        Layout.fillWidth: true
                        text: gp.game.name || ""
                        color: "white"
                        font.pointSize: Theme.fHero
                        font.bold: true
                        elide: Text.ElideRight
                    }
                    Label {
                        text: gp.subtitle
                        color: "#e0e0e0"
                        font.pointSize: Theme.fCaption
                    }
                }
            }

            // ---- 1 mode ------------------------------------------------------
            ColumnLayout {
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                spacing: Theme.s2
                StepTitle { number: 1; text: "How refrakt hooks in" }

                ModeCard {
                    Layout.fillWidth: true
                    title: "Inject — real depth"
                    badge: gp.game.mode_default === "inject" && gp.injectOk ? "Recommended" : ""
                    description: "Runs inside the game, so shadows, haze and focus effects use the game's exact depth. "
                               + "For Vulkan games and Windows games through Proton (DXVK / vkd3d)."
                    checked: gp.game.mode === "inject"
                    available: gp.injectOk
                    onPicked: rk.setGameMode(gp.gameId, "inject")
                }
                ModeCard {
                    Layout.fillWidth: true
                    title: "Overlay — works with any game"
                    badge: gp.game.mode_default !== "inject" || !gp.injectOk ? "Recommended" : ""
                    description: "Runs on the finished picture, outside the game. Depth is estimated by an AI model, "
                               + "so depth effects are a little softer. Safe with anti-cheat."
                    checked: gp.game.mode !== "inject"
                    available: true
                    onPicked: rk.setGameMode(gp.gameId, "overlay")
                }
                InlineMessage {
                    visible: gp.inj.allowed === false
                    kind: "error"
                    title: "Inject is turned off for this game"
                    text: (gp.inj.reason || "It is on refrakt's anti-cheat blocklist.")
                          + ((gp.inj.reason || "").indexOf("Overlay") >= 0 ? " There is no override." : " There is no override. Overlay mode works and is safe.")
                }
                InlineMessage {
                    visible: gp.inj.allowed !== false && gp.game.inject_supported === false
                    kind: "warn"
                    text: "This game draws with " + (gp.game.api === "opengl" ? "OpenGL" : "an API refrakt can't hook")
                          + ", so Inject can't reach it. Overlay works."
                }
                InlineMessage {
                    visible: gp.game.mode_forced === true
                    kind: "warn"
                    text: "You picked Inject before, but this game is now blocked. It will start in Overlay mode."
                }
                InlineMessage {
                    visible: gp.inj.allowed !== false && gp.game.api === "unknown" && gp.game.mode === "inject"
                    kind: "info"
                    text: "refrakt couldn't tell which graphics API this game uses. If the picture doesn't change, switch to Overlay."
                }
            }

            // ---- 2 play ------------------------------------------------------
            ColumnLayout {
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                Layout.bottomMargin: Theme.s6
                spacing: Theme.s2
                StepTitle { number: 2; text: "Play" }

                Card {
                    Layout.fillWidth: true
                    visible: gp.isSteam
                    Label {
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        text: gp.needsSetup
                              ? "Steam starts this game, so tell Steam to use refrakt once. Copy this line, then in Steam: "
                                + "right-click the game › <b>Properties</b> › <b>General</b> › <b>Launch options</b>, paste it and close the window."
                              : "Steam is set up: it starts this game through refrakt. A mode change here applies on the next start."
                        textFormat: Text.StyledText
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: Theme.s2
                        TextField {
                            id: launchField
                            Layout.fillWidth: true
                            readOnly: true
                            selectByMouse: true
                            font.family: "monospace"
                            text: gp.launchString
                            Accessible.name: "Steam launch options"
                        }
                        Button {
                            text: "Copy"
                            icon.name: "edit-copy"
                            highlighted: gp.needsSetup
                            onClicked: rk.copyText(launchField.text)
                        }
                    }
                    Label {
                        Layout.fillWidth: true
                        visible: gp.needsSetup && (gp.game.launch_options_current || "") !== ""
                        wrapMode: Text.WordWrap
                        color: Theme.subtext
                        font.pointSize: Theme.fCaption
                        text: "Your current launch options (" + (gp.game.launch_options_current || "") + ") are kept in the line above."
                    }
                    RowLayout {
                        spacing: Theme.s2
                        Label {
                            text: gp.needsSetup ? "⚠ Not set up yet" : "✓ Launch options are set"
                            color: gp.needsSetup ? Theme.warn : Theme.ok
                            font.bold: true
                        }
                        Item { Layout.fillWidth: true }
                        Button {
                            flat: true
                            text: "Open in Steam"
                            onClicked: rk.openUrl("steam://nav/games/details/" + gp.game.steam_appid)
                        }
                        Button {
                            flat: true
                            visible: gp.needsSetup
                            text: "Check again"
                            icon.name: "view-refresh"
                            onClicked: rk.refreshGames()
                        }
                    }
                }
                InlineMessage {
                    visible: !!gp.game.setup_hint
                    kind: "info"
                    text: gp.game.setup_hint || ""
                }

                Button {
                    id: playBtn
                    Layout.fillWidth: true
                    Layout.preferredHeight: 56
                    enabled: !gp.needsSetup && (gp.game.play_command || []).length > 0
                    highlighted: true
                    text: gp.needsSetup ? "Set up Steam first (step above)" : "▶   Play"
                    font.pointSize: Theme.fTitle
                    font.bold: true
                    onClicked: rk.play(gp.gameId)
                    Accessible.name: "Play " + (gp.game.name || "")
                    background: Rectangle {
                        radius: Theme.radius
                        color: !playBtn.enabled ? Theme.card : playBtn.down ? Qt.darker(Theme.accent, 1.2)
                             : playBtn.hovered ? Qt.lighter(Theme.accent, 1.1) : Theme.accent
                        border.color: playBtn.enabled ? "transparent" : Theme.border
                    }
                    contentItem: Label {
                        text: playBtn.text
                        font: playBtn.font
                        color: playBtn.enabled ? Theme.accentText : Theme.faint
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.faint
                    font.pointSize: Theme.fCaption
                    text: gp.game.mode === "inject"
                          ? "Starts the game with refrakt inside it. Press Home in game to open this panel."
                          : "Starts the game in refrakt's overlay (a gamescope window). Press Home in game to open this panel."
                }
                Button {
                    visible: gp.game.source === "custom"
                    flat: true
                    text: "Remove from the list"
                    icon.name: "edit-delete"
                    onClicked: { rk.removeGame(gp.gameId); gp.back() }
                }
            }
        }
    }

    component StepTitle: RowLayout {
        property int number: 1
        property alias text: lbl.text
        spacing: Theme.s2
        Layout.topMargin: Theme.s2
        Rectangle {
            width: 24; height: 24; radius: 12
            color: Theme.accent
            Label { anchors.centerIn: parent; text: parent.parent.number; color: Theme.accentText; font.bold: true }
        }
        Label { id: lbl; font.pointSize: Theme.fTitle; font.bold: true }
    }

    component ModeCard: Rectangle {
        id: mc
        property string title
        property string description
        property string badge
        property bool checked
        property bool available: true
        signal picked()
        radius: Theme.radius
        color: checked && available ? Theme.accentSoft : ma.containsMouse && available ? Theme.cardHover : Theme.card
        border.color: checked && available ? Theme.accent : Theme.border
        border.width: checked && available ? 2 : 1
        opacity: available ? 1 : 0.55
        implicitHeight: mcol.implicitHeight + 2 * Theme.s3
        Accessible.role: Accessible.RadioButton
        Accessible.name: title
        Accessible.checked: checked

        RowLayout {
            anchors.fill: parent
            anchors.margins: Theme.s3
            spacing: Theme.s3
            Rectangle {
                Layout.alignment: Qt.AlignTop
                Layout.topMargin: 2
                width: 20; height: 20; radius: 10
                color: "transparent"
                border.color: mc.checked && mc.available ? Theme.accent : Theme.faint
                border.width: 2
                Rectangle {
                    anchors.centerIn: parent
                    width: 10; height: 10; radius: 5
                    color: Theme.accent
                    visible: mc.checked && mc.available
                }
            }
            ColumnLayout {
                id: mcol
                Layout.fillWidth: true
                spacing: Theme.s1
                RowLayout {
                    Layout.fillWidth: true
                    Label { text: mc.title; font.bold: true; Layout.fillWidth: true; wrapMode: Text.WordWrap }
                    Chip { visible: mc.badge !== "" && mc.available; text: mc.badge; tint: Theme.ok }
                }
                Label {
                    Layout.fillWidth: true
                    text: mc.description
                    color: Theme.subtext
                    wrapMode: Text.WordWrap
                    font.pointSize: Theme.fCaption
                }
            }
        }
        MouseArea {
            id: ma
            anchors.fill: parent
            hoverEnabled: true
            enabled: mc.available
            cursorShape: Qt.PointingHandCursor
            onClicked: mc.picked()
        }
    }
}
