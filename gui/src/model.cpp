// SPDX-License-Identifier: MIT-0
#include "model.h"

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QSet>
#include <QStandardPaths>

#ifdef REFRAKT_PANEL_WITH_CORE
#include <refrakt/chain.h>
#include <refrakt/effect.h>
#include <refrakt/frame.h>
#endif

namespace refrakt::panel {

static QString envStr(const char* k) { return qEnvironmentVariable(k); }

QStringList effectDirs() {
    QStringList d;
    if (auto v = envStr("REFRAKT_EFFECTS_DIR"); !v.isEmpty()) d << v;
    if (auto v = envStr("REFRAKT_DATA_DIR"); !v.isEmpty()) d << v + QStringLiteral("/effects");
    QString xdg = envStr("XDG_DATA_HOME");
    if (xdg.isEmpty()) xdg = QDir::homePath() + QStringLiteral("/.local/share");
    d << xdg + QStringLiteral("/refrakt/effects");
#ifdef REFRAKT_DATADIR
    d << QStringLiteral(REFRAKT_DATADIR "/refrakt/effects");
#endif
    d << QStringLiteral("/usr/share/refrakt/effects");
#ifdef REFRAKT_PANEL_SOURCE_EFFECTS
    d << QStringLiteral(REFRAKT_PANEL_SOURCE_EFFECTS);
#endif
    d.removeDuplicates();
    return d;
}

static QStringList strList(const QJsonValue& v) {
    QStringList out;
    for (const auto& x : v.toArray())
        if (x.isString()) out << x.toString();
    return out;
}

QList<EffectMeta> parseEffectsJson(const QByteArray& json, QStringList* errors) {
    QList<EffectMeta> out;
    QJsonParseError pe{};
    QJsonDocument doc = QJsonDocument::fromJson(json, &pe);
    if (doc.isNull()) {
        if (errors) *errors << QStringLiteral("effects.json: ") + pe.errorString();
        return out;
    }
    QJsonArray arr = doc.isArray() ? doc.array() : doc.object().value(QStringLiteral("effects")).toArray();
    int rank = 0;
    for (const auto& v : arr) {
        QJsonObject o = v.toObject();
        EffectMeta m;
        m.name = o.value(QStringLiteral("name")).toString();
        if (m.name.isEmpty()) {
            if (errors) *errors << QStringLiteral("effects.json: entry without name skipped");
            continue;
        }
        m.stage = o.value(QStringLiteral("stage")).toString(QStringLiteral("FinalLook"));
        m.shader = o.value(QStringLiteral("shader")).toString();
        m.help = o.value(QStringLiteral("help")).toString();
        m.needs = strList(o.value(QStringLiteral("needs")));
        m.before = strList(o.value(QStringLiteral("before")));
        m.after = strList(o.value(QStringLiteral("after")));
        const QJsonObject on = o.value(QStringLiteral("optionalNeeds")).toObject();
        for (auto it = on.begin(); it != on.end(); ++it) m.optionalNeeds.insert(it.key(), it.value().toString());
        m.resolutionScale = o.value(QStringLiteral("resolutionScale")).toDouble(1.0);
        for (const auto& pv : o.value(QStringLiteral("params")).toArray()) {
            QJsonObject po = pv.toObject();
            ParamMeta p;
            p.name = po.value(QStringLiteral("name")).toString();
            if (p.name.isEmpty()) continue;
            p.type = po.value(QStringLiteral("type")).toString(QStringLiteral("Float"));
            p.def = po.value(QStringLiteral("def")).toDouble(0);
            p.min = po.value(QStringLiteral("min")).toDouble(p.type == QLatin1String("Bool") ? 0 : 0);
            p.max = po.value(QStringLiteral("max")).toDouble(1);
            if (p.max < p.min) std::swap(p.max, p.min);
            p.label = po.value(QStringLiteral("label")).toString(p.name);
            p.desc = po.value(QStringLiteral("desc")).toString();
            p.help = po.value(QStringLiteral("help")).toString();
            p.unit = po.value(QStringLiteral("unit")).toString();
            p.group = po.value(QStringLiteral("group")).toString();
            for (const auto& c : po.value(QStringLiteral("choices")).toArray()) p.choices << c.toString();
            p.scale = po.value(QStringLiteral("scale")).toDouble(1);
            if (!(p.scale > 0)) p.scale = 1;
            m.params << p;
        }
        m.rank = rank++;
        out << m;
    }
    return out;
}

EffectCatalog loadEffectCatalog() {
    EffectCatalog c;
    for (const QString& d : effectDirs()) {
        QFile f(d + QStringLiteral("/effects.json"));
        if (!f.open(QIODevice::ReadOnly)) continue;
        c.sources << f.fileName();
        for (auto& m : parseEffectsJson(f.readAll(), &c.errors)) {
            if (c.index.contains(m.name)) continue;
            m.rank = static_cast<int>(c.list.size());
            c.index.insert(m.name, static_cast<int>(c.list.size()));
            c.list << m;
        }
    }
    return c;
}

QString statsPath() {
    const QString sd = envStr("REFRAKT_STATS_DIR");
    if (!sd.isEmpty()) return sd + QStringLiteral("/stats.json");
    QString rt = envStr("XDG_RUNTIME_DIR");
    if (rt.isEmpty()) rt = QStringLiteral("/tmp");
    return rt + QStringLiteral("/refrakt/stats.json");
}

// Accept several spellings, the layer's exact keys are not fixed by contract.
static double numAny(const QJsonObject& o, std::initializer_list<const char*> keys, double def = 0) {
    for (const char* k : keys) {
        auto v = o.value(QLatin1String(k));
        if (v.isDouble()) return v.toDouble();
    }
    return def;
}

StatsSnapshot parseStatsJson(const QByteArray& json) {
    StatsSnapshot s;
    QJsonDocument doc = QJsonDocument::fromJson(json);
    if (!doc.isObject()) return s;
    QJsonObject o = doc.object();
    s.valid = true;
    s.enabled = o.value(QStringLiteral("enabled")).toBool(false);
    s.background = o.value(QStringLiteral("background")).toBool(false);
    s.fps = numAny(o, {"fps"});
    QJsonObject present = o.value(QStringLiteral("present_interval_ms")).toObject();  // core stats.json
    if (present.isEmpty()) present = o.value(QStringLiteral("present_ms")).toObject();
    s.p50 = numAny(o, {"present_p50_ms", "presentP50Ms", "p50_ms", "p50"}, numAny(present, {"p50"}));
    s.p99 = numAny(o, {"present_p99_ms", "presentP99Ms", "p99_ms", "p99"}, numAny(present, {"p99"}));
    QJsonValue gpu = o.value(QStringLiteral("gpu_ms"));
    if (gpu.isUndefined()) gpu = o.value(QStringLiteral("gpu"));
    s.gpuTotal = numAny(o, {"gpu_total_ms", "gpuTotalMs", "gpu_ms_total"});
    auto addPasses = [&](const QJsonValue& v) {
        if (v.isObject()) {
            QJsonObject po = v.toObject();
            for (auto it = po.begin(); it != po.end(); ++it) {
                if (it.key() == QLatin1String("total")) {
                    if (s.gpuTotal == 0) s.gpuTotal = it.value().toDouble();
                    continue;
                }
                if (it.value().isDouble()) s.passes << qMakePair(it.key(), it.value().toDouble());
            }
        } else if (v.isArray()) {
            for (const auto& e : v.toArray()) {
                if (e.isObject()) {
                    QJsonObject eo = e.toObject();
                    s.passes << qMakePair(eo.value(QStringLiteral("name")).toString(),
                                          numAny(eo, {"ms", "gpu_ms", "time_ms"}));
                } else if (e.isArray() && e.toArray().size() >= 2) {
                    s.passes << qMakePair(e.toArray().at(0).toString(), e.toArray().at(1).toDouble());
                }
            }
        }
    };
    if (gpu.isObject()) {
        QJsonObject g = gpu.toObject();
        if (g.contains(QStringLiteral("passes")) || g.contains(QStringLiteral("effects"))) {
            if (s.gpuTotal == 0) s.gpuTotal = numAny(g, {"total"});
            addPasses(g.value(QStringLiteral("passes")));
            addPasses(g.value(QStringLiteral("effects")));
        } else {
            addPasses(gpu);
        }
    } else if (gpu.isDouble()) {
        s.gpuTotal = gpu.toDouble();
    }
    addPasses(o.value(QStringLiteral("gpu_passes")));
    addPasses(o.value(QStringLiteral("gpuPasses")));
    addPasses(o.value(QStringLiteral("passes")));
    s.chain = strList(o.value(QStringLiteral("chain")));
    s.warnings = strList(o.value(QStringLiteral("warnings")));
    s.mode = o.value(QStringLiteral("mode")).toString();
    s.depthSource = o.value(QStringLiteral("depth_source")).toString();
    s.motionSource = o.value(QStringLiteral("motion_source")).toString();
    s.profile = o.value(QStringLiteral("profile")).toString();
    s.width = o.value(QStringLiteral("width")).toInt();
    s.height = o.value(QStringLiteral("height")).toInt();
    return s;
}

StatsSnapshot readStats() {
    QFile f(statsPath());
    if (!f.open(QIODevice::ReadOnly)) return {};
    StatsSnapshot s = parseStatsJson(f.readAll());
    QFileInfo fi(f.fileName());
    s.ageMs = fi.lastModified().msecsTo(QDateTime::currentDateTime());
    return s;
}

// ---- ordering --------------------------------------------------------------

QString refraktExe() {
    if (QString o = envStr("REFRAKT_CLI"); !o.isEmpty() && QFileInfo(o).isExecutable()) return o;
    QString p = QStandardPaths::findExecutable(QStringLiteral("refrakt"));
    if (p.isEmpty()) {
        QString local = QDir::homePath() + QStringLiteral("/.local/bin/refrakt");
        if (QFileInfo(local).isExecutable()) p = local;
    }
    return p;
}

#ifdef REFRAKT_PANEL_WITH_CORE
bool haveCoreOrdering() { return true; }

static std::vector<refrakt::EffectInfo> toInfos(const QStringList& chain, const EffectCatalog& cat,
                                                std::vector<size_t>* rank) {
    std::vector<refrakt::EffectInfo> infos;
    for (const QString& n : chain) {
        refrakt::EffectInfo i;
        i.name = n.toStdString();
        size_t r = static_cast<size_t>(cat.list.size()) + infos.size();  // unknown: after known, keep chain order
        if (const EffectMeta* m = cat.find(n)) {
            if (auto st = refrakt::parseStage(m->stage.toStdString())) i.stage = *st;
            for (const auto& x : m->needs) i.needs.push_back(x.toStdString());
            for (const auto& x : m->before) i.before.push_back(x.toStdString());
            for (const auto& x : m->after) i.after.push_back(x.toStdString());
            i.resolutionScale = static_cast<float>(m->resolutionScale);
            r = static_cast<size_t>(m->rank);
        }
        infos.push_back(std::move(i));
        if (rank) rank->push_back(r);
    }
    return infos;
}

OrderOutcome autoOrder(const QStringList& chain, const EffectCatalog& cat) {
    OrderOutcome o;
    std::vector<size_t> rank;
    auto infos = toInfos(chain, cat, &rank);
    std::vector<const refrakt::EffectInfo*> ptrs;
    for (auto& i : infos) ptrs.push_back(&i);
    refrakt::OrderResult r = refrakt::autoOrder(ptrs, rank);
    for (size_t idx : r.order)
        if (idx < static_cast<size_t>(chain.size())) o.order << chain[static_cast<int>(idx)];
    for (const auto& w : r.warnings) o.warnings << QString::fromStdString(w);
    for (const QString& n : chain)
        if (!cat.find(n)) o.warnings << QStringLiteral("%1: no metadata in effects.json (treated as FinalLook)").arg(n);
    o.ok = o.order.size() == chain.size();
    if (!o.ok) o.order = chain;
    return o;
}

QStringList validateChain(const QStringList& chain, const EffectCatalog& cat) {
    auto infos = toInfos(chain, cat, nullptr);
    std::vector<const refrakt::EffectInfo*> ptrs;
    for (auto& i : infos) ptrs.push_back(&i);
    QStringList out;
    for (const auto& w : refrakt::validateOrder(ptrs)) out << QString::fromStdString(w);
    for (const QString& n : chain)
        if (!cat.find(n)) out << QStringLiteral("%1: no metadata in effects.json").arg(n);
    return out;
}

#else
bool haveCoreOrdering() { return false; }


// Runs `refrakt order auto` on the *saved* config (the panel flushes first).
OrderOutcome autoOrder(const QStringList& chain, const EffectCatalog&) {
    OrderOutcome o;
    o.order = chain;
    QString exe = refraktExe();
    if (exe.isEmpty()) {
        o.warnings << QStringLiteral("auto order unavailable: `refrakt` not found and panel built without refrakt_core");
        return o;
    }
    QProcess p;
    p.start(exe, {QStringLiteral("order"), QStringLiteral("auto")});
    if (!p.waitForFinished(5000) || p.exitCode() != 0) {
        o.warnings << QStringLiteral("`refrakt order auto` failed: ") +
                          QString::fromLocal8Bit(p.readAllStandardError()).trimmed();
        return o;
    }
    const QStringList lines = QString::fromLocal8Bit(p.readAllStandardOutput()).split(QLatin1Char('\n'));
    for (const QString& l : lines) {
        if (l.startsWith(QLatin1String("order:"))) {
            QString rest = l.mid(6).trimmed();
            QStringList ord;
            if (rest != QLatin1String("(empty)"))
                for (const QString& n : rest.split(QStringLiteral("->"))) ord << n.trimmed();
            QSet<QString> a(ord.begin(), ord.end()), b(chain.begin(), chain.end());
            if (a == b) {
                o.order = ord;
                o.ok = true;
            }
        } else if (l.startsWith(QLatin1String("warning:"))) {
            o.warnings << l.mid(8).trimmed();
        }
    }
    return o;
}

// Minimal local checks; full validation needs refrakt_core.
QStringList validateChain(const QStringList& chain, const EffectCatalog& cat) {
    static const QStringList stages = {QStringLiteral("Analysis"), QStringLiteral("Scene"),
                                       QStringLiteral("Neural"), QStringLiteral("Temporal"),
                                       QStringLiteral("FinalLook")};
    QStringList out;
    int maxStage = -1;
    QString maxName;
    QSet<QString> seen;
    for (const QString& n : chain) {
        if (seen.contains(n)) out << QStringLiteral("%1 listed twice").arg(n);
        seen.insert(n);
        const EffectMeta* m = cat.find(n);
        if (!m) {
            out << QStringLiteral("%1: no metadata in effects.json").arg(n);
            continue;
        }
        int st = static_cast<int>(stages.indexOf(m->stage));
        if (st < maxStage)
            out << QStringLiteral("%1 before %2 (%3)").arg(maxName, n, m->stage);
        if (st > maxStage) {
            maxStage = st;
            maxName = n;
        }
    }
    int sv = static_cast<int>(chain.indexOf(QStringLiteral("split_view")));
    if (sv >= 0 && sv != chain.size() - 1) out << QStringLiteral("split_view is not last");
    return out;
}
#endif

}  // namespace refrakt::panel
