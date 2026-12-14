// SPDX-License-Identifier: MIT-0
// Look (preset) chooser: name + GPU cost in the list, description below.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ColumnLayout {
    id: pp
    property string current: ""
    property bool allowKeep: false   // first entry "" = keep whatever is active
    property bool compact: false     // status strip: just the box
    property bool showAdvanced: false
    signal picked(string name)
    spacing: Theme.s1

    readonly property var entries: {
        const out = []
        if (allowKeep) out.push({name: "", title: "Current look (no change)", cost: "", description: "", needsDepth: false})
        for (const p of rk.presets) {
            if (p.advanced && !showAdvanced && p.name !== current) continue
            out.push({name: p.name, title: p.name + (p.user ? "  (yours)" : ""), cost: p.cost,
                      description: p.description, needsDepth: p.needsDepth, cost4k: p.cost4k, cost1080: p.cost1080,
                      missing: p.missing || []})
        }
        return out
    }
    readonly property int currentIdx: {
        for (let i = 0; i < entries.length; ++i)
            if (entries[i].name === current) return i
        return -1
    }
    readonly property var info: currentIdx >= 0 ? entries[currentIdx] : null

    ComboBox {
        id: box
        Layout.fillWidth: true
        model: pp.entries
        textRole: "title"
        currentIndex: pp.currentIdx
        displayText: pp.info ? (pp.info.name === "" ? pp.info.title : pp.info.name + (pp.info.cost ? "   " + pp.info.cost : ""))
                             : (pp.current !== "" ? pp.current : "Choose a look…")
        onActivated: (i) => pp.picked(pp.entries[i].name)
        Accessible.name: "Look"
        delegate: ItemDelegate {
            required property var modelData
            required property int index
            width: ListView.view ? ListView.view.width : 300
            highlighted: box.highlightedIndex === index
            contentItem: ColumnLayout {
                spacing: 0
                RowLayout {
                    Layout.fillWidth: true
                    Label { text: modelData.title; font.bold: modelData.name === pp.current; Layout.fillWidth: true; elide: Text.ElideRight }
                    Label { text: modelData.cost || ""; color: Theme.subtext; font.pointSize: Theme.fCaption }
                }
                Label {
                    visible: !pp.compact && (modelData.description || "") !== ""
                    Layout.fillWidth: true
                    Layout.maximumWidth: 420
                    text: modelData.description || ""
                    color: Theme.subtext
                    font.pointSize: Theme.fCaption
                    elide: Text.ElideRight
                }
            }
        }
    }
    Label {
        visible: !pp.compact && pp.info !== null && (pp.info.description || "") !== ""
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        text: pp.info ? pp.info.description : ""
        color: Theme.subtext
    }
    RowLayout {
        visible: !pp.compact && pp.info !== null && pp.info.name !== ""
        spacing: Theme.s2
        Chip {
            visible: pp.info && pp.info.cost1080 >= 0
            text: pp.info && pp.info.cost1080 >= 0
                  ? "GPU " + pp.info.cost1080.toFixed(1) + " ms at 1080p" + (pp.info.cost4k >= 0 ? " · " + pp.info.cost4k.toFixed(1) + " ms at 4K" : "")
                  : ""
            tint: pp.info && pp.info.cost1080 >= 3 ? Theme.warn : Theme.ok
        }
        Chip {
            visible: pp.info && pp.info.cost1080 < 0
            text: "Cost shown while playing"
        }
        Chip {
            visible: pp.info && pp.info.needsDepth
            text: "uses depth"
            tint: Theme.accent
        }
    }
    // Presets that need an effect which is not installed are hidden from the
    // list (rule in the CLI: `refrakt preset list --all`); the active one stays
    // and says what is missing.
    Label {
        visible: !pp.compact && pp.info !== null && pp.info.missing !== undefined && pp.info.missing.length > 0
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        text: pp.info && pp.info.missing ? "Not installed (skipped): " + pp.info.missing.join(", ")
              + ". Install it in Settings → Shaders." : ""
        color: Theme.warn
        font.pointSize: Theme.fCaption
    }
}
