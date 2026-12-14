// SPDX-License-Identifier: MIT-0
// refrakt-panel v2 backend: everything the QML UI reads and changes.
// Same IPC as v1: edits only refrakt.ini (re-read, replay, atomic write) and
// preset files, reads $XDG_RUNTIME_DIR/refrakt/{stats,session}.json, and runs
// the `refrakt` CLI for games, imports, shader updates and DLSS5 status.
#pragma once

#include "inidoc.h"
#include "latency_logic.h"
#include "model.h"
#include "presets.h"
#include "ui_logic.h"

#include <QAbstractListModel>
#include <QDateTime>
#include <QObject>
#include <QStringList>
#include <QVariant>

#include <functional>
#include <set>
#include <vector>

class QTimer;

namespace refrakt::panel {

// The look's effect rows (enabled + switched-off ones the user keeps around).
class ChainModel : public QAbstractListModel {
    Q_OBJECT
    Q_PROPERTY(int count READ rowCount NOTIFY countChanged)
public:
    enum Role {
        NameRole = Qt::UserRole + 1, TitleRole, DescriptionRole, CategoryRole, StageRole,
        EnabledRole, CostRole, CostTextRole, NeedsDepthRole, HasParamsRole, KnownRole
    };
    struct Row {
        QString name;
        bool enabled = true;
        double costMs = -1;
    };
    explicit ChainModel(const EffectCatalog* cat, QObject* parent = nullptr) : QAbstractListModel(parent), cat_(cat) {}
    int rowCount(const QModelIndex& = {}) const override { return static_cast<int>(rows_.size()); }
    QVariant data(const QModelIndex& i, int role) const override;
    QHash<int, QByteArray> roleNames() const override;

    void setRows(const QList<Row>& r);
    const QList<Row>& rows() const { return rows_; }
    bool moveRow(int from, int to);
    void setEnabledAt(int row, bool on);
    void setCosts(const QHash<QString, double>& ms);
    int indexOf(const QString& name) const;
signals:
    void countChanged();

private:
    const EffectCatalog* cat_;
    QList<Row> rows_;
};

class Backend : public QObject {
    Q_OBJECT
    // config
    Q_PROPERTY(bool enabled READ enabled WRITE setEnabled NOTIFY configChanged)
    // [depth] enabled / [motion] enabled: estimated depth (refraktd) and motion vectors.
    Q_PROPERTY(bool aiDepth READ aiDepth WRITE setAiDepth NOTIFY configChanged)
    Q_PROPERTY(bool motionVectors READ motionVectors WRITE setMotionVectors NOTIFY configChanged)
    Q_PROPERTY(int latencyChoice READ latencyChoice NOTIFY configChanged)  // 0 off, 1 cap, 2 lowest
    Q_PROPERTY(int capFps READ capFps NOTIFY configChanged)
    Q_PROPERTY(bool fpsTargetOn READ fpsTargetOn NOTIFY configChanged)
    Q_PROPERTY(int fpsTarget READ fpsTarget NOTIFY configChanged)
    Q_PROPERTY(int leadUs READ leadUs NOTIFY configChanged)
    Q_PROPERTY(bool smoothMotion READ smoothMotion NOTIFY configChanged)
    // [upscale] filter / render_scale (refrakt run only; docs/upscale.md)
    Q_PROPERTY(QString upscaleFilter READ upscaleFilter NOTIFY configChanged)
    Q_PROPERTY(QString renderScale READ renderScale NOTIFY configChanged)
    Q_PROPERTY(QString latencyLabel READ latencyLabel NOTIFY configChanged)
    Q_PROPERTY(bool manualOrder READ manualOrder NOTIFY configChanged)
    Q_PROPERTY(QString configPath READ configPathQ CONSTANT)
    Q_PROPERTY(QString presetsDir READ presetsDirQ CONSTANT)
    Q_PROPERTY(QStringList chainWarnings READ chainWarnings NOTIFY configChanged)
    // presets
    Q_PROPERTY(QVariantList presets READ presets NOTIFY presetsChanged)
    Q_PROPERTY(QString currentPreset READ currentPreset NOTIFY configChanged)
    Q_PROPERTY(bool presetModified READ presetModified NOTIFY configChanged)
    // live
    Q_PROPERTY(bool live READ live NOTIFY statsChanged)
    Q_PROPERTY(double fps READ fps NOTIFY statsChanged)
    Q_PROPERTY(double frameMs READ frameMs NOTIFY statsChanged)
    Q_PROPERTY(double p99Ms READ p99Ms NOTIFY statsChanged)
    Q_PROPERTY(double gpuMs READ gpuMs NOTIFY statsChanged)
    Q_PROPERTY(bool bypassed READ bypassed NOTIFY statsChanged)
    Q_PROPERTY(QString modeTitle READ modeTitle NOTIFY statsChanged)
    Q_PROPERTY(QString gameName READ gameName NOTIFY statsChanged)
    Q_PROPERTY(QString resolution READ resolution NOTIFY statsChanged)
    Q_PROPERTY(QString depthSource READ depthSource NOTIFY statsChanged)
    Q_PROPERTY(bool depthOk READ depthOk NOTIFY statsChanged)
    Q_PROPERTY(QString depthDetail READ depthDetail NOTIFY statsChanged)
    Q_PROPERTY(QString motionSource READ motionSource NOTIFY statsChanged)
    Q_PROPERTY(bool motionOk READ motionOk NOTIFY statsChanged)
    Q_PROPERTY(QString motionDetail READ motionDetail NOTIFY statsChanged)
    // "inject" / "overlay" while a game runs (stats mode) or forced with --mode
    // (tests); "" when idle: the UI then shows every setting, labelled by mode.
    Q_PROPERTY(QString panelMode READ panelMode NOTIFY statsChanged)
    // stats depth_source / motion_source as reported ("engine", "model", ...).
    Q_PROPERTY(QString depthSourceKey READ depthSourceKey NOTIFY statsChanged)
    Q_PROPERTY(QString motionSourceKey READ motionSourceKey NOTIFY statsChanged)
    // Can a depth / motion effect run in the current mode with the current switches?
    Q_PROPERTY(bool depthUsable READ depthUsable NOTIFY statsChanged)
    Q_PROPERTY(bool motionUsable READ motionUsable NOTIFY statsChanged)
    // The enabled look has an effect that needs depth / motion.
    Q_PROPERTY(bool lookNeedsDepth READ lookNeedsDepth NOTIFY statsChanged)
    Q_PROPERTY(bool lookNeedsMotion READ lookNeedsMotion NOTIFY statsChanged)
    Q_PROPERTY(QStringList warnings READ warnings NOTIFY statsChanged)
    // games
    Q_PROPERTY(QVariantList games READ games NOTIFY gamesChanged)
    Q_PROPERTY(bool gamesLoading READ gamesLoading NOTIFY gamesChanged)
    Q_PROPERTY(QString gamesError READ gamesError NOTIFY gamesChanged)
    // misc
    Q_PROPERTY(QVariantMap dlss5 READ dlss5 NOTIFY dlss5Changed)
    // `refrakt nvidia-files status --json`: store contents and "needs files" hints
    Q_PROPERTY(QVariantMap nvFiles READ nvFiles NOTIFY nvFilesChanged)
    // from-author shader packs (opt-in, personal use): [{pack, author, url, licence, licence_summary, notice, installed, entries}]
    Q_PROPERTY(QVariantList authorPacks READ authorPacks NOTIFY authorPacksChanged)
    Q_PROPERTY(QString busyText READ busyText NOTIFY busyChanged)
    Q_PROPERTY(bool cliFound READ cliFound CONSTANT)
    Q_PROPERTY(ChainModel* chain READ chain CONSTANT)
    // Look tab: every available effect by category ({title, tools, reshade,
    // effects:[{name,title,description,active,needsDepth,hasParams,costText,reshade}]}).
    Q_PROPERTY(QVariantList effectGroups READ effectGroups NOTIFY effectsChanged)
    Q_PROPERTY(bool reshadeListed READ reshadeListed NOTIFY effectsChanged)
    // Look tab "Enabled": the effects that are on, in the order they run (same entries as effectGroups).
    Q_PROPERTY(QVariantList enabledEffects READ enabledEffects NOTIFY effectsChanged)
    Q_PROPERTY(QString enabledCostText READ enabledCostText NOTIFY effectsChanged)
    // Settings: refraktd model ({current, file, models:{quality|fast|stock:{file,title,installed}}}).
    Q_PROPERTY(QVariantMap depthModel READ depthModel NOTIFY depthModelChanged)
    // Per-game effect hints (data/game_hints.json via `refrakt games list --json`) for the
    // running game, else the game last opened in Play: {id, name, engine, unverified,
    // effects:{<effect>:{rec: on|off|off_unless, reason, unless?, unverified}}}; {} if none.
    Q_PROPERTY(QVariantMap gameHints READ gameHints NOTIFY hintsChanged)
    // What this GPU supports (`refrakt gpu --json`; $REFRAKT_GPU_VENDOR / --gpu-vendor mock it):
    // {known, vendor, aiDepth, nvidia, aiDepthReason, nvidiaReason}. Unknown = all offered.
    Q_PROPERTY(QVariantMap gpu READ gpu NOTIFY gpuChanged)

public:
    explicit Backend(QObject* parent = nullptr);

    bool enabled() const { return doc_.getBool("general", "enabled", true); }
    void setEnabled(bool on);
    bool aiDepth() const { return doc_.getBool("depth", "enabled", true); }
    void setAiDepth(bool on);
    bool motionVectors() const { return doc_.getBool("motion", "enabled", true); }
    void setMotionVectors(bool on);
    int latencyChoice() const;
    int capFps() const { return readLatency(doc_).capFps; }
    bool fpsTargetOn() const { return readFpsTarget(doc_).on; }
    int fpsTarget() const { return readFpsTarget(doc_).fps; }
    int leadUs() const { return readLatency(doc_).leadUs; }
    bool smoothMotion() const { return readLatency(doc_).smoothMotion; }
    QString upscaleFilter() const { return QString::fromStdString(doc_.get("upscale", "filter", "auto")); }
    QString renderScale() const { return QString::fromStdString(doc_.get("upscale", "render_scale", "1")); }
    QString latencyLabel() const;
    bool manualOrder() const { return doc_.get("general", "order", "auto") == "manual"; }
    QString configPathQ() const { return cfgPath_; }
    QString presetsDirQ() const;
    QStringList chainWarnings() const { return chainWarnings_; }
    QVariantList presets() const { return presets_; }
    QString currentPreset() const;
    bool presetModified() const;
    bool live() const { return live_; }
    double fps() const { return stats_.fps; }
    double frameMs() const { return stats_.p50 > 0 ? stats_.p50 : (stats_.fps > 0 ? 1000.0 / stats_.fps : 0); }
    double p99Ms() const { return stats_.p99; }
    double gpuMs() const { return stats_.gpuTotal; }
    bool bypassed() const { return live_ && !stats_.enabled; }
    QString modeTitle() const;
    QString gameName() const { return gameName_; }
    QVariantMap gameHints() const { return gameHints_; }
    QString resolution() const;
    QString depthSource() const { return depthSource_; }
    bool depthOk() const { return depthOk_; }
    QString depthDetail() const { return depthDetail_; }
    QString motionSource() const { return motionSource_; }
    bool motionOk() const { return motionOk_; }
    QString motionDetail() const { return motionDetail_; }
    QString panelMode() const;
    QString depthSourceKey() const { return live_ ? stats_.depthSource : QString(); }
    QString motionSourceKey() const { return live_ ? stats_.motionSource : QString(); }
    bool depthUsable() const;
    bool motionUsable() const;
    bool lookNeedsDepth() const { return needsDepth_; }
    bool lookNeedsMotion() const { return needsMotion_; }
    // Q_INVOKABLE for QML: does a setting belong to the current mode (ui_logic settingVisible)?
    Q_INVOKABLE bool settingVisible(const QString& setting) const;
    QStringList warnings() const { return warnings_; }
    QVariantList games() const { return games_; }
    bool gamesLoading() const { return gamesLoading_; }
    QString gamesError() const { return gamesError_; }
    QVariantMap dlss5() const { return dlss5_; }
    QVariantMap nvFiles() const { return nvFiles_; }
    QVariantList authorPacks() const { return authorPacks_; }
    QString busyText() const { return busyText_; }
    bool cliFound() const { return !refraktExe().isEmpty(); }
    ChainModel* chain() { return chain_; }
    QVariantList effectGroups() const { return effectGroups_; }
    bool reshadeListed() const { return fxListed_; }
    QVariantList enabledEffects() const { return enabledEffects_; }
    QString enabledCostText() const { return enabledCost_; }
    QVariantMap depthModel() const { return depthModel_; }
    QVariantMap gpu() const;
    // GPU-dependent settings (ui_logic settingAvailable): ai_depth, ai_fallback, depth_model,
    // nv_sleep, smooth_motion, dlss5, nvidia_files, framewarp.
    Q_INVOKABLE bool settingAvailable(const QString& setting) const;
    Q_INVOKABLE QString unavailableText(const QString& setting) const;
    Q_INVOKABLE void refreshGpu();

    // latency / order
    Q_INVOKABLE void setLatency(int choice, int capFps, int leadUs, bool smoothMotion);
    // [general] fps_target: hold `fps` by lowering effect quality (off = 0)
    Q_INVOKABLE void setFpsTarget(bool on, int fps);
    Q_INVOKABLE void setManualOrder(bool manual);
    // post-mode upscaling: filter auto|fsr|sgsr|nis|linear, render scale "1" | "1.5" | "2" ...
    Q_INVOKABLE void setUpscale(const QString& filter, const QString& renderScale);
    Q_INVOKABLE void autoOrderNow();
    // presets
    Q_INVOKABLE void applyPreset(const QString& name);
    Q_INVOKABLE bool savePreset(const QString& name);
    Q_INVOKABLE void deletePreset(const QString& name);
    // Save dialog: {ok, overwrite, message} for a typed name (built-ins refused,
    // a user preset of that name is replaced) and the name it starts with.
    Q_INVOKABLE QVariantMap checkSaveName(const QString& name) const;
    Q_INVOKABLE QString defaultSaveName() const;
    // All ReShade techniques (`refrakt fx list`), listed in the Look tab on demand.
    Q_INVOKABLE void listReshadeEffects();
    void relistReshadeEffects();
    Q_INVOKABLE void refreshDepthModel();
    Q_INVOKABLE void setDepthModel(const QString& key);
    Q_INVOKABLE QVariantMap presetInfo(const QString& name) const;
    // Optional heavy parts of a look ([preset] optional): rows {id, label, cost
    // ("≈1.1 ms" for the current output size, 1080p when unknown), costMs,
    // available, reason, enabled}; [] for a look without them.
    Q_INVOKABLE QVariantList presetOptions(const QString& name) const;
    // Stores [panel] options.<name> (and ask.<name> = false when dontAsk) and,
    // when `name` is the current look, rebuilds its chain with these parts.
    Q_INVOKABLE void setPresetOptions(const QString& name, const QStringList& enabled, bool dontAsk);
    Q_INVOKABLE bool presetAsk(const QString& name) const;
    Q_INVOKABLE void importReshade(const QString& fileOrUrl);
    Q_INVOKABLE void updateShaders();
    // `refrakt preset list --json --all`: which presets use effects that are not
    // installed (hidden in the picker until they are). Run at start, after
    // "Update shaders", imports and saves.
    Q_INVOKABLE void refreshPresetAvailability();
    // effects
    Q_INVOKABLE QVariantList effectCatalog() const;  // [{title, effects:[{name,title,description,active,advanced}]}]
    Q_INVOKABLE void addEffect(const QString& name);
    Q_INVOKABLE void removeEffect(const QString& name);
    Q_INVOKABLE void setEffectEnabled(const QString& name, bool on);
    // Look tab switch: adds the effect to the look if needed (off keeps its settings).
    Q_INVOKABLE void setEffectOn(const QString& name, bool on);
    Q_INVOKABLE void moveEffect(int from, int to);
    // Move an enabled effect one place up (-1) or down (+1) among the enabled ones (Alt+Up/Down).
    Q_INVOKABLE void moveEnabled(const QString& name, int delta);
    // Drag & drop: make `name` the index-th enabled effect (clamped); switched-off
    // rows keep their places. In auto order this switches the look to your own
    // order. One config write (order + chain together). false: nothing changed.
    Q_INVOKABLE bool moveTo(const QString& name, int index);
    // Order warnings for an enabled order (the saved one, or a row being dragged):
    // {rows: {name: [text]}, other: [text]}. rows = "X should run after Y" style
    // warnings on the effect they are about, with effect titles; other = the rest
    // (catalog problems). Live during a drag: nothing is saved.
    Q_INVOKABLE QVariantMap orderWarnings(const QStringList& enabledOrder) const;
    // [{key, label, isBool, isInt, min, max, def, value, step, changed, desc, help, unit, scale, group, choices}]
    Q_INVOKABLE QVariantList params(const QString& effect) const;
    // Longer overview of an effect from effects.json ("" if none).
    Q_INVOKABLE QString effectHelp(const QString& effect) const;
    Q_INVOKABLE void setParam(const QString& effect, const QString& key, double value);
    Q_INVOKABLE void resetParam(const QString& effect, const QString& key);
    Q_INVOKABLE void resetEffect(const QString& effect);
    Q_INVOKABLE QString formatValue(double v, double step) const;
    // games
    Q_INVOKABLE void refreshGames();
    Q_INVOKABLE QVariantMap game(const QString& id) const;
    Q_INVOKABLE void setGameMode(const QString& id, const QString& mode);
    Q_INVOKABLE void setGamePreset(const QString& id, const QString& preset);
    Q_INVOKABLE void addGame(const QString& pathOrUrl);
    Q_INVOKABLE void removeGame(const QString& id);
    Q_INVOKABLE bool play(const QString& id);
    // The game whose hints the Look tab shows when no game is running (Play > game page).
    Q_INVOKABLE void setFocusGame(const QString& id);
    // "Recommended for this game": switch off the enabled effects the hints mark off /
    // off unless... Only on this click; returns how many were switched off.
    Q_INVOKABLE int applyGameHints();
    // misc
    Q_INVOKABLE void refreshDlss5();
    Q_INVOKABLE void refreshNvFiles();
    Q_INVOKABLE void refreshAuthorPacks();
    Q_INVOKABLE void fetchAuthorPack(const QString& pack);  // the user accepted its notice
    Q_INVOKABLE void copyText(const QString& t);
    Q_INVOKABLE void openUrl(const QString& url);
    Q_INVOKABLE void close();

    QString summary() const;  // --selftest text
    int configWrites() const { return configWrites_; }  // refrakt.ini writes so far (--selftest --drag)
    // Load games from a JSON file instead of running the CLI (tests/screenshots).
    void setGamesJsonFile(const QString& f) { gamesJsonFile_ = f; }
    // Tests/screenshots: read stats from this file and treat it as live; force the mode.
    void setStatsFile(const QString& f) { statsFile_ = f; pollStats(); }
    void setModeOverride(const QString& m) { modeOverride_ = m; updateStatus(); }
    // Tests/screenshots: pretend this GPU (nvidia | amd | intel | none), no CLI call.
    void setGpuOverride(const QString& vendor);

signals:
    void configChanged();
    void presetsChanged();
    void statsChanged();
    void gamesChanged();
    void dlss5Changed();
    void nvFilesChanged();
    void authorPacksChanged();
    void busyChanged();
    void toast(const QString& text, bool error);
    // A look with optional parts was chosen and [panel] ask.<name> is not false:
    // the Look page opens its (non-blocking) options popup.
    void presetOptionsRequested(const QString& name);
    void gameAdded(const QString& id);
    void closeRequested();
    void effectsChanged();
    void depthModelChanged();
    void hintsChanged();
    void gpuChanged();

private:
    void edit(std::function<void(IniDoc&)> fn, bool immediate = false);
    refrakt::panel::OptionCaps optionCaps() const;
    std::set<std::string> presetEnabled(const QString& name, const IniDoc& preset,
                                        const std::vector<std::string>& with = {}) const;
    void flush();
    void pollConfig();
    void pollStats();
    void updateStatus();  // depth / motion lines from stats_ + config
    void reloadAll();
    void rebuildChain();
    void writeChainFromRows();
    QStringList lookWarnings(const QStringList& enabled) const;  // validateChain, look problems only
    void refreshPresets();
    void refreshWarnings();
    void rebuildEffectGroups();
    void setBusy(const QString& t);
    void runCli(const QStringList& args, std::function<void(int, const QByteArray&, const QByteArray&)> done,
                int timeoutMs = 120000);
    void loadGamesJson(const QByteArray& json, bool fromCache);
    void updateGameLocal(const QString& id, const QString& key, const QVariant& v);
    void updateHints();

    QString cfgPath_;
    IniDoc doc_;
    QDateTime cfgMtime_;
    qint64 cfgSize_ = -1;
    EffectCatalog cat_;
    // ReShade .fx sliders (ui_min/ui_max/ui_type), from `refrakt-fx-check --params`;
    // compiled once per effect name and cached.
    mutable QHash<QString, QList<ParamMeta>> fxParams_;
    const QList<ParamMeta>* paramList(const QString& effect) const;
    StatsSnapshot stats_;
    bool live_ = false;
    QString gameName_, depthSource_, depthDetail_, motionSource_, motionDetail_;
    bool depthOk_ = true, motionOk_ = true, needsDepth_ = false, needsMotion_ = false;
    QString statsFile_, modeOverride_;
    QStringList warnings_, chainWarnings_;
    int configWrites_ = 0;
    std::vector<std::function<void(IniDoc&)>> pending_;
    QTimer* flushTimer_ = nullptr;
    ChainModel* chain_ = nullptr;
    QVariantList presets_;
    refrakt::panel::PresetAvailability presetAvail_;
    bool retiredNoteShown_ = false;  // "Photoreal was merged into Bodycam" note, once per run
    QVariantList games_;
    bool gamesLoading_ = false;
    QString gamesError_;
    QString gamesJsonFile_;
    QVariantMap dlss5_;
    QVariantMap nvFiles_;
    QVariantList authorPacks_;
    QString busyText_;
    QVariantList effectGroups_;
    QVariantList enabledEffects_;
    QString enabledCost_;
    QStringList fxAll_;
    bool fxListed_ = false;
    QVariantMap depthModel_;
    QString sessionGameId_, focusGameId_;
    QVariantMap gameHints_;
    GpuCaps caps_;
    QString gpuOverride_, gateMode_;
    EffectGate gateFor(const QString& name) const;
};

}  // namespace refrakt::panel
