// SPDX-License-Identifier: MIT-0
// Game picture: local art file, theme icon name, or a coloured initial.
import QtQuick
import QtQuick.Controls

Rectangle {
    id: art
    property var game: ({})
    property string kind: "art"   // art (portrait) | hero | header | icon
    // first available picture for this kind: [key, path]
    readonly property var choice: {
        const g = game || {}
        const order = kind === "hero" ? ["hero", "header", "art", "icon"]
                    : kind === "header" ? ["header", "hero", "art", "icon"]
                    : kind === "art" ? ["art", "icon", "header"]
                    : ["icon", "art"]
        for (const k of order)
            if (g[k]) return [k, g[k]]
        return ["", ""]
    }
    readonly property bool isIcon: choice[0] === "icon"
    readonly property string src: {
        const p = choice[1]
        if (!p) return ""
        if (p.startsWith("/")) return "file://" + p
        return "image://icon/" + p
    }
    radius: 6
    color: img.status === Image.Ready && !isIcon ? "transparent" : hue()
    clip: true

    function hue() {
        const n = (game && game.name) ? game.name : "?"
        let h = 0
        for (let i = 0; i < n.length; ++i) h = (h * 31 + n.charCodeAt(i)) % 360
        return Qt.hsla(h / 360, Theme.dark ? 0.35 : 0.45, Theme.dark ? 0.32 : 0.62, 1)
    }

    Image {
        id: img
        anchors.fill: parent
        anchors.margins: art.isIcon ? parent.width * 0.18 : 0
        source: art.src
        asynchronous: true
        cache: true
        fillMode: art.isIcon ? Image.PreserveAspectFit : Image.PreserveAspectCrop
        sourceSize.width: art.kind === "hero" || art.kind === "header" ? 960 : 160
        smooth: true
    }
    Label {
        anchors.centerIn: parent
        visible: img.status !== Image.Ready
        text: ((art.game && art.game.name) ? art.game.name : "?").charAt(0).toUpperCase()
        color: "white"
        font.pointSize: Math.max(Theme.fBody, art.height * 0.3)
        font.bold: true
    }
}
