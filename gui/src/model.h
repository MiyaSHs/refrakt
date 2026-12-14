// SPDX-License-Identifier: MIT-0
// Data the panel shows: effects.json metadata, stats.json, chain ordering.
#pragma once

#include <QHash>
#include <QList>
#include <QPair>
#include <QString>
#include <QStringList>

namespace refrakt::panel {

struct ParamMeta {
    QString name, type = QStringLiteral("Float"), label;
    double def = 0, min = 0, max = 1;
    // Panel text from effects.json: one-line description, longer help, display
    // unit, display scale (value shown = stored value x scale) and section
    // (Strength / Look / Quality / Inputs / Advanced / Debug; "" = none).
    QString desc, help, unit, group;
    QStringList choices;  // names of the values min, min+1, ... (Int settings that pick a mode)
    double scale = 1;
};

struct EffectMeta {
    QString name, stage = QStringLiteral("FinalLook"), shader;
    QString help;  // longer overview shown above the settings
    QStringList needs, before, after;
    // effects.json optionalNeeds: provider -> the parameter that requests it ("" = always)
    QHash<QString, QString> optionalNeeds;
    double resolutionScale = 1.0;
    QList<ParamMeta> params;
    int rank = 0;  // position in effects.json (registry order)
};

// Directories searched for effects.json, in priority order (first file wins on
// duplicate names): $REFRAKT_EFFECTS_DIR, $REFRAKT_DATA_DIR/effects,
// $XDG_DATA_HOME/refrakt/effects, REFRAKT_DATADIR/effects (compile define),
// /usr/share/refrakt/effects, REFRAKT_PANEL_SOURCE_EFFECTS (compile define).
QStringList effectDirs();

// Parse one effects.json text (array, or object with "effects" array).
QList<EffectMeta> parseEffectsJson(const QByteArray& json, QStringList* errors = nullptr);

struct EffectCatalog {
    QList<EffectMeta> list;              // merged, in registry order
    QHash<QString, int> index;           // name -> position in list
    QStringList sources;                 // files read
    QStringList errors;
    const EffectMeta* find(const QString& n) const {
        auto it = index.find(n);
        return it == index.end() ? nullptr : &list[*it];
    }
};
EffectCatalog loadEffectCatalog();

struct StatsSnapshot {
    bool valid = false;
    bool enabled = false;
    bool background = false;  // written by a capture/background instance (REFRAKT_BACKGROUND)
    double fps = 0, p50 = 0, p99 = 0, gpuTotal = 0;
    QList<QPair<QString, double>> passes;  // name -> GPU ms
    QStringList chain, warnings;
    QString mode;
    QString depthSource, motionSource;  // stats.json depth_source / motion_source ("" = not reported)
    QString profile;  // active per-game profile file, empty = none
    int width = 0, height = 0;
    qint64 ageMs = -1;  // since file mtime
};
QString statsPath();  // $XDG_RUNTIME_DIR/refrakt/stats.json
StatsSnapshot parseStatsJson(const QByteArray& json);
StatsSnapshot readStats();

// Ordering. With refrakt_core linked (REFRAKT_PANEL_WITH_CORE) this calls
// refrakt::autoOrder / validateOrder; otherwise autoOrder shells out to
// `refrakt order auto` and validate() only reports metadata problems.
struct OrderOutcome {
    bool ok = false;
    QStringList order;
    QStringList warnings;
};
bool haveCoreOrdering();
QString refraktExe();  // $REFRAKT_CLI, `refrakt` in PATH or ~/.local/bin, "" if missing
OrderOutcome autoOrder(const QStringList& chain, const EffectCatalog& cat);
QStringList validateChain(const QStringList& chain, const EffectCatalog& cat);

}  // namespace refrakt::panel
