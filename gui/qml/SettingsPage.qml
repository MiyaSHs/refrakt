// SPDX-License-Identifier: MIT-0
// Settings: latency, depth model, DLSS5 helper status, shaders, files.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: sp
    property bool active: false
    onActiveChanged: if (active) { rk.refreshDlss5(); rk.refreshNvFiles(); rk.refreshDepthModel(); rk.refreshAuthorPacks() }

    function setLat(choice) { rk.setLatency(choice, capBox.value, rk.leadUs, rk.smoothMotion) }
    // GPU gate (rk.gpu, `refrakt gpu --json`): unknown counts as available.
    readonly property bool nv: rk.gpu.nvidia !== false
    readonly property bool ai: rk.gpu.aiDepth !== false
    // the model choice also works for the slow Vulkan path (it never starts refraktd)
    readonly property bool aiModel: ai || rk.gpu.aiDepthSlow === true
    readonly property string aiWhy: (rk.gpu.aiDepthReason || "") !== ""
                                    ? rk.gpu.aiDepthReason
                                    : "needs a Vulkan 1.3 GPU with fp16 compute (or NVIDIA with CUDA)"

    ScrollView {
        id: sv
        anchors.fill: parent
        contentWidth: availableWidth
        clip: true

        ColumnLayout {
            width: sv.availableWidth
            spacing: Theme.s4

            // ---- latency -------------------------------------------------------
            Card {
                Layout.fillWidth: true
                Layout.margins: Theme.s4
                Layout.bottomMargin: 0
                Label { text: "Latency"; font.pointSize: Theme.fTitle; font.bold: true }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    font.pointSize: Theme.fCaption
                    text: "How refrakt paces frames. Applies at once while a game runs."
                }
                ButtonGroup { id: latGroup }
                LatChoice {
                    choice: 3
                    title: "Automatic (default)"
                    hint: sp.nv
                          ? "Inject mode: NVIDIA low-latency sleep when the driver has it, else refrakt's queue limiter; backs off when the game has its own Reflex. Overlay mode: no pacing (the frame lead below lowers latency)."
                          : "Inject mode: refrakt's queue limiter (the NVIDIA low-latency sleep needs an NVIDIA GPU). Overlay mode: no pacing (the frame lead below lowers latency)."
                }
                LatChoice {
                    choice: 0
                    title: "Off"
                    hint: "refrakt doesn't pace frames; the game decides."
                }
                LatChoice {
                    choice: 1
                    title: "Cap the frame rate"
                    hint: "Steady frame pacing with a precise limiter. A cap a few fps under your refresh rate feels smoothest."
                    SpinBox {
                        id: capBox
                        from: 1
                        to: 1000
                        editable: true
                        value: rk.capFps
                        onValueModified: rk.setLatency(1, value, rk.leadUs, rk.smoothMotion)
                        Accessible.name: "Frame rate cap"
                    }
                    Label { text: "fps" }
                }
                LatChoice {
                    choice: 2
                    radioName: "latLowestRadio"
                    available: sp.nv
                    title: "Lowest latency (NVIDIA Reflex-style)"
                    hint: sp.nv ? "Uses the NVIDIA low-latency sleep when the driver has it, otherwise the limiter."
                                : "NVIDIA GPU only. On this GPU it acts like Automatic: refrakt's own queue limiter."
                }
                Rectangle { Layout.fillWidth: true; height: 1; color: Theme.border; Layout.topMargin: Theme.s2 }
                // [general] fps_target (core fps_target.h): quality steps, not a cap
                RowLayout {
                    objectName: "fpsTarget"
                    Layout.fillWidth: true
                    spacing: Theme.s2
                    Switch {
                        id: fpsTargetSwitch
                        objectName: "fpsTargetSwitch"
                        text: "Hold a frame rate"
                        checked: rk.fpsTargetOn
                        onToggled: rk.setFpsTarget(checked, fpsTargetBox.value)
                    }
                    Item { Layout.fillWidth: true }
                    SpinBox {
                        id: fpsTargetBox
                        from: 10
                        to: 1000
                        editable: true
                        value: rk.fpsTarget
                        onValueModified: rk.setFpsTarget(rk.fpsTargetOn, value)
                        Accessible.name: "Frame rate to hold"
                    }
                    Label { text: "fps" }
                }
                Label {
                    objectName: "fpsTargetHint"
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    font.pointSize: Theme.fCaption
                    text: "When the game drops below this rate, refrakt lowers its own effects step by step (fewer AO, reflection and GI samples, lower effect resolution, fewer AI depth updates) and raises them again once there is room. It never goes above your settings and does not cap the frame rate. If lowering does not help (the game itself is the limit), it stops trying for a while."
                }
                Rectangle { Layout.fillWidth: true; height: 1; color: Theme.border; Layout.topMargin: Theme.s2 }
                Switch {
                    objectName: "smoothMotionSwitch"
                    text: "NVIDIA Smooth Motion (driver frame generation)"
                    enabled: sp.nv
                    checked: rk.smoothMotion && enabled
                    onToggled: rk.setLatency(rk.latencyChoice, rk.capFps, rk.leadUs, checked)
                }
                Label {
                    visible: !sp.nv
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    font.pointSize: Theme.fCaption
                    text: "Smooth Motion is an NVIDIA driver feature: needs an NVIDIA GPU."
                }
                // gamescope frame lead: Overlay mode only (hidden in Inject mode)
                Label {
                    visible: rk.settingVisible("frame_lead") && rk.panelMode === ""
                    text: "Overlay mode only"; font.bold: true; Layout.topMargin: Theme.s1
                }
                RowLayout {
                    objectName: "frameLead"
                    visible: rk.settingVisible("frame_lead")
                    Layout.fillWidth: true
                    Label { text: "Frame lead"; Layout.fillWidth: true }
                    ComboBox {
                        id: leadBox
                        model: [{t: "Off (stock gamescope)", v: 0}, {t: "3 ms", v: 3000}, {t: "6 ms (default)", v: 6000}]
                        textRole: "t"
                        currentIndex: rk.leadUs === 0 ? 0 : rk.leadUs === 3000 ? 1 : rk.leadUs === 6000 ? 2 : -1
                        displayText: currentIndex >= 0 ? currentText : (rk.leadUs / 1000) + " ms (custom)"
                        onActivated: (i) => rk.setLatency(rk.latencyChoice, rk.capFps, model[i].v, rk.smoothMotion)
                    }
                }
                Label {
                    visible: rk.settingVisible("frame_lead")
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    font.pointSize: Theme.fCaption
                    text: "Wakes the overlay (gamescope) earlier so each frame catches the next screen refresh."
                }
                // post-mode upscaling ([upscale] in refrakt.ini, docs/upscale.md)
                RowLayout {
                    objectName: "renderScale"
                    visible: rk.settingVisible("upscale")
                    Layout.fillWidth: true
                    Label { text: "Game resolution"; Layout.fillWidth: true }
                    ComboBox {
                        model: [{t: "Native", v: "1"}, {t: "75 % (faster)", v: "1.333"},
                                {t: "67 % (faster)", v: "1.5"}, {t: "50 % (fastest)", v: "2"}]
                        textRole: "t"
                        currentIndex: model.findIndex(m => Math.abs(parseFloat(m.v) - parseFloat(rk.renderScale)) < 0.01)
                        displayText: currentIndex >= 0 ? currentText : (100 / parseFloat(rk.renderScale)).toFixed(0) + " % (custom)"
                        onActivated: (i) => rk.setUpscale(rk.upscaleFilter, model[i].v)
                    }
                }
                RowLayout {
                    objectName: "upscaleFilter"
                    visible: rk.settingVisible("upscale")
                    Layout.fillWidth: true
                    Label { text: "Upscaler"; Layout.fillWidth: true }
                    ComboBox {
                        model: [{t: "Auto (best for the GPU budget)", v: "auto"}, {t: "AMD FSR 1", v: "fsr"},
                                {t: "Snapdragon GSR 1", v: "sgsr"}, {t: "NVIDIA NIS", v: "nis"},
                                {t: "Bilinear", v: "linear"}]
                        textRole: "t"
                        currentIndex: model.findIndex(m => m.v === rk.upscaleFilter)
                        displayText: currentIndex >= 0 ? currentText : rk.upscaleFilter
                        onActivated: (i) => rk.setUpscale(model[i].v, rk.renderScale)
                    }
                }
                Label {
                    visible: rk.settingVisible("upscale")
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    font.pointSize: Theme.fCaption
                    text: "Below native the game renders fewer pixels and gamescope upscales them; effects run before the upscale."
                }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.faint
                    font.pointSize: Theme.fCaption
                    text: rk.settingVisible("frame_lead") ? "Frame lead, game resolution, upscaler and Smooth Motion apply the next time a game starts."
                                                          : "Smooth Motion applies the next time a game starts."
                }
            }

            // ---- depth model ---------------------------------------------------------
            Card {
                id: dmCard
                objectName: "depthModelCard"
                // AI depth model: Overlay mode only (Inject uses the game's depth).
                visible: rk.settingVisible("depth_model")
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                readonly property string cur: rk.depthModel.current || ""
                readonly property var models: rk.depthModel.models || ({})
                Label { text: "Depth model"; font.pointSize: Theme.fTitle; font.bold: true }
                InlineMessage {
                    objectName: "depthModelUnavailable"
                    visible: !sp.ai
                    kind: "info"
                    title: rk.gpu.aiDepthSlow === true ? "AI depth available (slow) on this GPU" : "AI depth unavailable on this GPU"
                    text: rk.gpu.aiDepthSlow === true
                          ? rk.gpu.aiDepthNote
                          : sp.aiWhy + ". The depth service (refraktd) is not started here; Inject mode uses the game's own depth."
                }
                InlineMessage {
                    objectName: "depthModelVulkanNote"
                    visible: sp.ai && rk.gpu.aiDepthExperimental === true
                    kind: "info"
                    text: rk.gpu.aiDepthNote || ""
                }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    font.pointSize: Theme.fCaption
                    text: "In Overlay mode depth (for shadows, haze, GI) is estimated by an AI model. "
                          + "Switching restarts the depth service; effects pause for a second."
                }
                ButtonGroup { id: dmGroup }
                Repeater {
                    model: [
                        {key: "quality", title: "refrakt v6 (quality)", hint: "Our model trained on real game depth. Best edges and range."},
                        {key: "fast", title: "refrakt fast", hint: "Smaller version of our model: less GPU time, a bit softer."},
                        {key: "stock", title: "Stock Depth Anything V2 Small", hint: "The original model refrakt started with."}
                    ]
                    delegate: ColumnLayout {
                        required property var modelData
                        readonly property var info: dmCard.models[modelData.key] || ({})
                        Layout.fillWidth: true
                        spacing: 0
                        RadioButton {
                            objectName: "depthModel_" + modelData.key
                            text: modelData.title + (info.installed === false ? "  (not installed)" : "")
                            enabled: sp.aiModel && info.installed !== false && rk.busyText === ""
                            checked: dmCard.cur === modelData.key
                            ButtonGroup.group: dmGroup
                            onClicked: if (dmCard.cur !== modelData.key) rk.setDepthModel(modelData.key)
                        }
                        Label {
                            Layout.fillWidth: true
                            Layout.leftMargin: 32
                            wrapMode: Text.WordWrap
                            color: Theme.subtext
                            font.pointSize: Theme.fCaption
                            text: modelData.hint
                        }
                    }
                }
                Label {
                    visible: dmCard.cur === "custom"
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.warn
                    font.pointSize: Theme.fCaption
                    text: "A custom model is set (" + (rk.depthModel.file || "") + "). Pick one above to replace it."
                }
                Label {
                    visible: dmCard.cur === ""
                    color: Theme.faint
                    font.pointSize: Theme.fCaption
                    text: rk.cliFound ? "Checking…" : "The refrakt command is missing (refrakt install)."
                }
            }

            // ---- DLSS5 helper ------------------------------------------------------
            Card {
                id: dlCard
                objectName: "dlss5Card"
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                RowLayout {
                    Layout.fillWidth: true
                    Label { text: "DLSS5 helper"; font.pointSize: Theme.fTitle; font.bold: true; Layout.fillWidth: true }
                    ToolButton {
                        objectName: "dlss5Refresh"
                        enabled: sp.nv
                        icon.name: "view-refresh"
                        text: icon.name === "" ? "⟳" : ""
                        display: AbstractButton.IconOnly
                        onClicked: rk.refreshDlss5()
                        Accessible.name: "Check DLSS5 helper again"
                    }
                }
                readonly property string st: rk.dlss5.state || ""
                Label {
                    visible: !sp.nv
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.warn
                    text: "Needs an NVIDIA RTX GPU: DLSS5 is not available on this GPU."
                }
                RowLayout {
                    visible: sp.nv
                    spacing: Theme.s2
                    Rectangle {
                        width: 12; height: 12; radius: 6
                        color: dlCard.st === "running" ? Theme.ok
                             : dlCard.st === "" || dlCard.st === "unknown" ? Theme.faint
                             : rk.dlss5.installed ? Theme.warn : Theme.faint
                    }
                    Label {
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        text: rk.dlss5.message || "Checking…"
                    }
                }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    font.pointSize: Theme.fCaption
                    text: "Optional. The DLSS5 effect (neural rendering, RTX only) talks to your own dlssnr-helper. "
                          + "Without it the effect simply does nothing."
                }
            }

            // ---- NVIDIA files (refrakt nvidia-files) ------------------------------------
            Card {
                id: nvCard
                objectName: "nvFilesCard"
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                readonly property var comps: rk.nvFiles.components || {}
                readonly property var hints: rk.nvFiles.hints || []
                RowLayout {
                    Layout.fillWidth: true
                    Label { text: "NVIDIA files"; font.pointSize: Theme.fTitle; font.bold: true; Layout.fillWidth: true }
                    ToolButton {
                        objectName: "nvFilesRefresh"
                        enabled: sp.nv
                        icon.name: "view-refresh"
                        text: icon.name === "" ? "⟳" : ""
                        display: AbstractButton.IconOnly
                        onClicked: rk.refreshNvFiles()
                        Accessible.name: "Check NVIDIA files again"
                    }
                }
                Label {
                    visible: !sp.nv
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.warn
                    text: "Only used on an NVIDIA GPU (DLSS, Frame Warp, DLSS5): not needed on this GPU."
                }
                Repeater {
                    model: sp.nv ? ["latewarp", "dlssnr"] : []
                    RowLayout {
                        required property string modelData
                        readonly property var c: nvCard.comps[modelData] || {}
                        spacing: Theme.s2
                        Rectangle {
                            width: 12; height: 12; radius: 6
                            color: c.warning ? Theme.warn : c.present ? Theme.ok : Theme.faint
                        }
                        Label {
                            Layout.fillWidth: true
                            wrapMode: Text.WordWrap
                            text: (c.label || modelData) + ": "
                                  + (c.versions && c.versions.length ? c.versions[0]
                                     : c.user_folder ? (c.user_folder.version || "present") + " (your files folder)"
                                     : rk.nvFiles.components ? "needs files" : "unknown")
                        }
                    }
                }
                Repeater {
                    model: sp.nv ? nvCard.hints : []
                    Label {
                        required property string modelData
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        color: Theme.subtext
                        font.pointSize: Theme.fCaption
                        text: modelData
                    }
                }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    font.pointSize: Theme.fCaption
                    text: "refrakt never ships NVIDIA files. `refrakt nvidia-files scan` finds them in your installed "
                          + "games, `refrakt nvidia-files get all` keeps a local copy."
                }
            }

            // ---- shaders ------------------------------------------------------------
            Card {
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                Label { text: "Shaders"; font.pointSize: Theme.fTitle; font.bold: true }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    text: "refrakt downloads some third-party shaders (for example CRCGI global illumination) instead of shipping them. "
                          + "They are refreshed once a day when you play; update now to get fixes at once."
                }
                Button {
                    text: "Update shaders"
                    icon.name: "download"
                    enabled: rk.busyText === ""
                    onClicked: rk.updateShaders()
                }
            }

            // ---- from-author shader packs (opt-in) ----------------------------------
            Card {
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                visible: rk.authorPacks.length > 0
                Label { text: "Effects from their authors"; font.pointSize: Theme.fTitle; font.bold: true }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    text: "Popular effects whose licences don't let refrakt ship them. Turning one on downloads it "
                          + "unmodified from its author's GitHub, for your personal use. Off by default."
                }
                Repeater {
                    model: rk.authorPacks
                    delegate: RowLayout {
                        required property var modelData
                        Layout.fillWidth: true
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 0
                            Label {
                                text: modelData.pack + " · " + modelData.author
                                font.bold: true
                            }
                            Label {
                                Layout.fillWidth: true
                                wrapMode: Text.WordWrap
                                color: Theme.subtext
                                font.pointSize: Theme.fCaption
                                text: (modelData.entries || []).map(e => e.id).join(", ") + " · " + (modelData.licence || "")
                            }
                        }
                        Switch {
                            checked: modelData.installed === true
                            // Installing needs consent; removing is not offered here (delete the folder).
                            enabled: !modelData.installed && rk.busyText === ""
                            onToggled: {
                                if (checked) { checked = false; consentDialog.pack = modelData; consentDialog.open() }
                            }
                        }
                    }
                }
            }

            Dialog {
                id: consentDialog
                property var pack: ({})
                title: "Download " + (consentDialog.pack.pack || "") + "?"
                modal: true
                parent: Overlay.overlay
                anchors.centerIn: parent
                width: Math.min(parent ? parent.width - 2 * Theme.s6 : 460, 480)
                footer: DialogButtonBox {
                    Button {
                        text: "Download for personal use"
                        highlighted: true
                        DialogButtonBox.buttonRole: DialogButtonBox.AcceptRole
                    }
                    Button { text: "Cancel"; DialogButtonBox.buttonRole: DialogButtonBox.RejectRole }
                }
                onAccepted: rk.fetchAuthorPack(consentDialog.pack.pack)
                ColumnLayout {
                    anchors.fill: parent
                    spacing: Theme.s2
                    Label {
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        text: "Downloaded from " + (consentDialog.pack.author || "") + " (" + (consentDialog.pack.url || "") + ") for your personal use, unmodified."
                    }
                    Label {
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        color: Theme.subtext
                        text: "Licence: " + (consentDialog.pack.licence || "") + "\n" + (consentDialog.pack.licence_summary || "")
                    }
                    Label {
                        text: "<a href=\"" + (consentDialog.pack.url || "") + "\">Read the full licence at the source</a>"
                        onLinkActivated: link => rk.openUrl(link)
                    }
                }
            }

            // ---- files ----------------------------------------------------------------
            Card {
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                Layout.bottomMargin: Theme.s6
                Label { text: "Files"; font.pointSize: Theme.fTitle; font.bold: true }
                GridLayout {
                    columns: 3
                    columnSpacing: Theme.s2
                    Layout.fillWidth: true
                    Label { text: "Settings"; color: Theme.subtext }
                    Label { text: rk.configPath; Layout.fillWidth: true; elide: Text.ElideMiddle; font.family: "monospace"; font.pointSize: Theme.fCaption }
                    Button {
                        flat: true; text: "Open folder"
                        onClicked: rk.openUrl("file://" + rk.configPath.substring(0, rk.configPath.lastIndexOf("/")))
                    }
                    Label { text: "Your looks"; color: Theme.subtext }
                    Label { text: rk.presetsDir; Layout.fillWidth: true; elide: Text.ElideMiddle; font.family: "monospace"; font.pointSize: Theme.fCaption }
                    Button { flat: true; text: "Open folder"; onClicked: rk.openUrl("file://" + rk.presetsDir) }
                }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.faint
                    font.pointSize: Theme.fCaption
                    text: "Shortcuts: Home or Esc closes the panel · Ctrl+1/2/3 switch tabs."
                }
            }
        }
    }

    component LatChoice: ColumnLayout {
        id: lc
        property int choice
        property string title
        property string hint
        property bool available: true   // GPU gate: greyed out, not hidden
        property string radioName: ""
        default property alias extra: extraRow.data
        Layout.fillWidth: true
        spacing: 0
        RowLayout {
            spacing: Theme.s2
            RadioButton {
                objectName: lc.radioName
                enabled: lc.available
                text: lc.title
                checked: rk.latencyChoice === lc.choice
                ButtonGroup.group: latGroup
                onClicked: sp.setLat(lc.choice)
            }
            RowLayout { id: extraRow; spacing: Theme.s1 }
        }
        Label {
            Layout.fillWidth: true
            Layout.leftMargin: 32
            wrapMode: Text.WordWrap
            color: Theme.subtext
            font.pointSize: Theme.fCaption
            text: lc.hint
        }
    }
}
