// SPDX-License-Identifier: MIT-0
#include "backend.h"

#include "presets.h"
#include "ui_logic.h"

#include <QClipboard>
#include <QCoreApplication>
#include <QDesktopServices>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QGuiApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QRegularExpression>
#include <QSaveFile>
#include <QSet>
#include <QStandardPaths>
#include <QTimer>
#include <QUrl>

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdlib>

#include <sys/types.h>

namespace refrakt::panel {

static QString qs(const std::string& s) { return QString::fromStdString(s); }
static std::string ss(const QString& s) { return s.toStdString(); }
static QStringList qlist(const std::vector<std::string>& v) {
    QStringList out;
    for (const auto& s : v) out << qs(s);
    return out;
}
static std::vector<std::string> slist(const QStringList& v) {
    std::vector<std::string> out;
    for (const auto& s : v) out.push_back(ss(s));
    return out;
}
static std::string effSection(const QString& n) { return "effect." + ss(n); }
static QString localPath(const QString& pathOrUrl) {
    if (pathOrUrl.startsWith(QLatin1String("file:"))) return QUrl(pathOrUrl).toLocalFile();
    return pathOrUrl;
}
static QString runtimeDir() {
    QString rt = qEnvironmentVariable("XDG_RUNTIME_DIR");
    if (rt.isEmpty()) rt = QStringLiteral("/tmp");
    return rt + QStringLiteral("/refrakt");
}
static QString gamesCachePath() {
    QString c = qEnvironmentVariable("XDG_CACHE_HOME");
    if (c.isEmpty()) c = QDir::homePath() + QStringLiteral("/.cache");
    return c + QStringLiteral("/refrakt/games.json");
}

// ---- ChainModel ---------------------------------------------------------------

QHash<int, QByteArray> ChainModel::roleNames() const {
    return {{NameRole, "name"},           {TitleRole, "title"},       {DescriptionRole, "description"},
            {CategoryRole, "category"},   {StageRole, "stage"},       {EnabledRole, "active"},
            {CostRole, "cost"},           {CostTextRole, "costText"}, {NeedsDepthRole, "needsDepth"},
            {HasParamsRole, "hasParams"}, {KnownRole, "known"}};
}

QVariant ChainModel::data(const QModelIndex& i, int role) const {
    if (!i.isValid() || i.row() >= rows_.size()) return {};
    const Row& r = rows_[i.row()];
    const EffectMeta* m = cat_->find(r.name);
    switch (role) {
    case NameRole: return r.name;
    case TitleRole: return qs(effectInfo(ss(r.name)).title);
    case DescriptionRole: return qs(effectInfo(ss(r.name)).description);
    case CategoryRole: return qs(categoryTitle(effectInfo(ss(r.name)).category));
    case StageRole: return m ? m->stage : QString();
    case EnabledRole: return r.enabled;
    case CostRole: return r.costMs;
    case CostTextRole:
        if (!r.enabled) return QStringLiteral("off");
        return r.costMs >= 0 ? QStringLiteral("%1 ms").arg(r.costMs, 0, 'f', r.costMs < 1 ? 2 : 1) : QStringLiteral("—");
    case NeedsDepthRole: {
        std::vector<std::string> needs;
        if (m) needs = slist(m->needs);
        return effectNeedsDepth(ss(r.name), needs);
    }
    // .fx sliders are read lazily (compiling the effect) when the row is expanded
    case HasParamsRole: return m ? !m->params.isEmpty() : r.name.startsWith(QLatin1String("fx:"));
    case KnownRole: return m != nullptr;
    }
    return {};
}

void ChainModel::setRows(const QList<Row>& r) {
    // Same names in the same order: update in place (keeps QML delegates alive).
    bool same = r.size() == rows_.size();
    for (int i = 0; same && i < r.size(); ++i) same = r[i].name == rows_[i].name;
    if (same) {
        for (int i = 0; i < r.size(); ++i) {
            double c = rows_[i].costMs;
            rows_[i] = r[i];
            if (rows_[i].costMs < 0) rows_[i].costMs = c;
        }
        if (!rows_.isEmpty()) emit dataChanged(index(0), index(static_cast<int>(rows_.size()) - 1));
        return;
    }
    beginResetModel();
    rows_ = r;
    endResetModel();
    emit countChanged();
}

bool ChainModel::moveRow(int from, int to) {
    if (from < 0 || to < 0 || from >= rows_.size() || to >= rows_.size() || from == to) return false;
    beginMoveRows({}, from, from, {}, to > from ? to + 1 : to);
    rows_.move(from, to);
    endMoveRows();
    return true;
}

void ChainModel::setEnabledAt(int row, bool on) {
    if (row < 0 || row >= rows_.size()) return;
    rows_[row].enabled = on;
    emit dataChanged(index(row), index(row));
}

void ChainModel::setCosts(const QHash<QString, double>& ms) {
    for (int i = 0; i < rows_.size(); ++i) {
        double c = ms.value(rows_[i].name, -1);
        if (c != rows_[i].costMs) {
            rows_[i].costMs = c;
            emit dataChanged(index(i), index(i), {CostRole, CostTextRole});
        }
    }
}

int ChainModel::indexOf(const QString& name) const {
    for (int i = 0; i < rows_.size(); ++i)
        if (rows_[i].name == name) return i;
    return -1;
}

// ---- Backend: setup / config I/O ----------------------------------------------

Backend::Backend(QObject* parent) : QObject(parent) {
    cfgPath_ = qs(configPath());
    chain_ = new ChainModel(&cat_, this);
    flushTimer_ = new QTimer(this);
    flushTimer_->setSingleShot(true);
    flushTimer_->setInterval(150);
    connect(flushTimer_, &QTimer::timeout, this, &Backend::flush);
    auto* poll = new QTimer(this);
    poll->setInterval(1000);
    connect(poll, &QTimer::timeout, this, [this] {
        pollConfig();
        pollStats();
    });
    poll->start();
    connect(chain_, &QAbstractItemModel::modelReset, this, &Backend::rebuildEffectGroups);
    connect(chain_, &QAbstractItemModel::layoutChanged, this, &Backend::rebuildEffectGroups);
    connect(chain_, &QAbstractItemModel::dataChanged, this, &Backend::rebuildEffectGroups);
    connect(chain_, &QAbstractItemModel::rowsInserted, this, &Backend::rebuildEffectGroups);
    connect(chain_, &QAbstractItemModel::rowsRemoved, this, &Backend::rebuildEffectGroups);
    connect(chain_, &QAbstractItemModel::rowsMoved, this, &Backend::rebuildEffectGroups);
    reloadAll();
    refreshPresetAvailability();
    refreshGpu();
    pollStats();
    // Cached game list first (instant), then a fresh scan.
    QFile cache(gamesCachePath());
    if (cache.open(QIODevice::ReadOnly)) loadGamesJson(cache.readAll(), true);
}

void Backend::edit(std::function<void(IniDoc&)> fn, bool immediate) {
    fn(doc_);
    pending_.push_back(std::move(fn));
    if (immediate) flush();
    else flushTimer_->start();
    emit configChanged();
}

void Backend::flush() {
    flushTimer_->stop();
    if (pending_.empty()) return;
    std::string text;
    IniDoc d;
    if (readFile(ss(cfgPath_), &text)) d.parse(text);
    for (auto& fn : pending_) fn(d);
    pending_.clear();
    if (!writeFileAtomic(ss(cfgPath_), d.text())) {
        emit toast(QStringLiteral("Could not save %1. Is the folder writable?").arg(cfgPath_), true);
        return;
    }
    doc_ = d;
    ++configWrites_;
    QFileInfo fi(cfgPath_);
    cfgMtime_ = fi.lastModified();
    cfgSize_ = fi.size();
    refreshWarnings();
    emit configChanged();
}

void Backend::pollConfig() {
    if (!pending_.empty()) return;
    QFileInfo fi(cfgPath_);
    QDateTime m = fi.exists() ? fi.lastModified() : QDateTime();
    qint64 sz = fi.exists() ? fi.size() : -1;
    if (m == cfgMtime_ && sz == cfgSize_) return;
    reloadAll();
}

void Backend::reloadAll() {
    std::string text;
    doc_ = IniDoc();
    if (readFile(ss(cfgPath_), &text)) doc_.parse(text);
    QFileInfo fi(cfgPath_);
    cfgMtime_ = fi.exists() ? fi.lastModified() : QDateTime();
    cfgSize_ = fi.exists() ? fi.size() : -1;
    cat_ = loadEffectCatalog();
    rebuildChain();
    // also with an empty / missing refrakt.ini (no chain change is signalled
    // then, and the effect list stayed empty on a first start)
    rebuildEffectGroups();
    refreshPresets();
    refreshWarnings();
    emit configChanged();
}

void Backend::setEnabled(bool on) {
    if (on == enabled()) return;
    edit([on](IniDoc& d) { d.set("general", "enabled", on ? "true" : "false"); }, true);
    emit toast(on ? QStringLiteral("refrakt is on") : QStringLiteral("refrakt is off (game picture unchanged)"), false);
}

void Backend::setAiDepth(bool on) {
    if (on == aiDepth()) return;
    if (on && !caps_.aiDepth) {  // the switch is greyed out; never ask for CPU inference
        emit toast(qs(settingUnavailableText("ai_depth", caps_)), true);
        return;
    }
    edit([on](IniDoc& d) { d.set("depth", "enabled", on ? "true" : "false"); }, true);
    updateStatus();
    if (panelMode() == QLatin1String("inject"))
        emit toast(on ? QStringLiteral("AI depth fallback on: used only while the game's depth is missing")
                      : QStringLiteral("AI depth fallback off: the game's own depth is still used"), false);
    else
        emit toast(on ? QStringLiteral("AI depth on") : QStringLiteral("AI depth off: depth effects are skipped"), false);
}

void Backend::setMotionVectors(bool on) {
    if (on == motionVectors()) return;
    edit([on](IniDoc& d) { d.set("motion", "enabled", on ? "true" : "false"); }, true);
    updateStatus();
    emit toast(on ? QStringLiteral("Motion vectors on") : QStringLiteral("Motion vectors off: motion effects are skipped"), false);
}

int Backend::latencyChoice() const {
    switch (readLatency(doc_).choice) {
    case LatencyChoice::Off: return 0;
    case LatencyChoice::Cap: return 1;
    case LatencyChoice::Lowest: return 2;
    case LatencyChoice::Auto: return 3;
    }
    return 0;
}

QString Backend::latencyLabel() const {
    const LatencySettings ls = readLatency(doc_);
    switch (ls.choice) {
    case LatencyChoice::Off: return QStringLiteral("Latency: off");
    case LatencyChoice::Cap: return QStringLiteral("Cap %1 fps").arg(ls.capFps);
    case LatencyChoice::Lowest: return QStringLiteral("Lowest latency");
    case LatencyChoice::Auto: return QStringLiteral("Latency: auto");
    }
    return {};
}

void Backend::setLatency(int choice, int capFps, int leadUs, bool smooth) {
    LatencySettings ls;
    ls.choice = choice == 3 ? LatencyChoice::Auto
              : choice == 2 ? LatencyChoice::Lowest
              : choice == 1 ? LatencyChoice::Cap : LatencyChoice::Off;
    ls.capFps = std::clamp(capFps, 1, 1000);
    ls.leadUs = std::clamp(leadUs, 0, 50000);
    ls.smoothMotion = smooth;
    edit([ls](IniDoc& d) { writeLatency(d, ls); });
}

void Backend::setFpsTarget(bool on, int fps) {
    FpsTargetSetting t;
    t.on = on;
    t.fps = std::clamp(fps, 10, 1000);
    edit([t](IniDoc& d) { writeFpsTarget(d, t); });
}

void Backend::setUpscale(const QString& filter, const QString& scale) {
    const std::string f = filter.toStdString(), s = scale.toStdString();
    edit([f, s](IniDoc& d) {
        d.set("upscale", "filter", f.empty() ? "auto" : f);
        d.set("upscale", "render_scale", s.empty() ? "1" : s);
    });
}

void Backend::setManualOrder(bool manual) {
    if (manual == manualOrder()) return;
    edit([manual](IniDoc& d) { d.set("general", "order", manual ? "manual" : "auto"); }, true);
    if (!manual) autoOrderNow();
}

QString Backend::presetsDirQ() const { return qs(presetsDir()); }

// ---- chain rows -------------------------------------------------------------------
// Rows = the enabled chain plus effects the user switched off but kept
// ([panel] rows). In auto order the enabled rows are shown in the order the
// layer will run them.

void Backend::rebuildChain() {
    QStringList chain = qlist(splitList(doc_.get("general", "chain", "")));
    chain.removeDuplicates();
    if (!manualOrder() && !chain.isEmpty() && haveCoreOrdering()) {
        OrderOutcome o = autoOrder(chain, cat_);
        if (o.ok) chain = o.order;
    }
    QStringList rows = qlist(splitList(doc_.get("panel", "rows", "")));
    rows.removeDuplicates();
    QSet<QString> chainSet(chain.begin(), chain.end());
    for (const auto& n : chain)
        if (!rows.contains(n)) rows << n;
    int ci = 0;
    for (auto& n : rows)
        if (chainSet.contains(n)) n = chain[ci++];
    QHash<QString, double> ms;
    for (const auto& p : stats_.passes) ms.insert(p.first, p.second);
    QList<ChainModel::Row> out;
    for (const auto& n : rows) out.push_back({n, chainSet.contains(n), live_ ? ms.value(n, -1) : -1});
    chain_->setRows(out);
}

void Backend::writeChainFromRows() {
    // Auto order: every add/remove/toggle re-sorts the enabled effects before
    // they are written, so the saved chain (what the layer runs and what the
    // warnings check) is always in automatic order, not click order.
    if (!manualOrder() && haveCoreOrdering()) {
        QStringList en;
        for (const auto& r : chain_->rows())
            if (r.enabled) en << r.name;
        OrderOutcome o = en.size() > 1 ? autoOrder(en, cat_) : OrderOutcome{};
        if (o.ok && o.order.size() == en.size()) {
            QList<ChainModel::Row> rows = chain_->rows();
            int k = 0;
            for (auto& r : rows)
                if (r.enabled) {
                    const QString n = o.order[k++];
                    r = {n, true, -1};
                }
            chain_->setRows(rows);
        }
    }
    QStringList enabled, all;
    for (const auto& r : chain_->rows()) {
        all << r.name;
        if (r.enabled) enabled << r.name;
    }
    std::string ch = joinList(slist(enabled)), rows = joinList(slist(all));
    edit([ch, rows](IniDoc& d) {
        d.set("general", "chain", ch);
        d.set("panel", "rows", rows);
    });
    refreshWarnings();
}

void Backend::autoOrderNow() {
    flush();
    QStringList enabled;
    for (const auto& r : chain_->rows())
        if (r.enabled) enabled << r.name;
    OrderOutcome o = autoOrder(enabled, cat_);
    if (!o.ok) {
        emit toast(QStringLiteral("Automatic order failed: ") + o.warnings.join(QStringLiteral("; ")), true);
        return;
    }
    std::string ch = joinList(slist(o.order));
    edit([ch](IniDoc& d) {
        d.set("general", "order", "auto");
        d.set("general", "chain", ch);
    }, true);
    rebuildChain();
    writeChainFromRows();
    flush();
    emit toast(QStringLiteral("Effects sorted automatically"), false);
}

void Backend::addEffect(const QString& name) {
    QList<ChainModel::Row> rows = chain_->rows();
    int i = chain_->indexOf(name);
    if (i >= 0) {
        setEffectEnabled(name, true);
        return;
    }
    rows.push_back({name, true, -1});
    chain_->setRows(rows);
    writeChainFromRows();
    if (!enabled()) edit([](IniDoc& d) { d.set("general", "enabled", "true"); });
    if (!manualOrder()) {
        flush();
        rebuildChain();
    }
}

void Backend::removeEffect(const QString& name) {
    QList<ChainModel::Row> rows = chain_->rows();
    int i = chain_->indexOf(name);
    if (i < 0) return;
    rows.removeAt(i);
    chain_->setRows(rows);
    writeChainFromRows();
}

void Backend::setEffectEnabled(const QString& name, bool on) {
    int i = chain_->indexOf(name);
    if (i < 0) return;
    chain_->setEnabledAt(i, on);
    writeChainFromRows();
    // Switching an effect on is a request to see it: turn refrakt on as well.
    if (on && !enabled()) edit([](IniDoc& d) { d.set("general", "enabled", "true"); });
    if (on && !manualOrder()) {
        flush();
        rebuildChain();
    }
}

void Backend::setEffectOn(const QString& name, bool on) {
    if (on && gateFor(name).blocked) {  // greyed out in the Look tab; switching off always works
        emit toast(qs(gateFor(name).note), true);
        return;
    }
    if (chain_->indexOf(name) >= 0) setEffectEnabled(name, on);
    else if (on) addEffect(name);
}

void Backend::moveEnabled(const QString& name, int delta) {
    if (delta == 0) return;
    int at = -1, k = 0;
    for (const auto& r : chain_->rows()) {
        if (!r.enabled) continue;
        if (r.name == name) at = k;
        ++k;
    }
    if (at >= 0) moveTo(name, at + delta);
}

bool Backend::moveTo(const QString& name, int index) {
    std::vector<OrderRow> r;
    QHash<QString, double> cost;
    for (const auto& x : chain_->rows()) {
        r.push_back({ss(x.name), x.enabled});
        cost.insert(x.name, x.costMs);
    }
    if (!moveEnabledTo(r, ss(name), index)) return false;
    QList<ChainModel::Row> rows;
    for (const auto& x : r) rows.push_back({qs(x.name), x.enabled, cost.value(qs(x.name), -1)});
    // Dragging in auto order means "my own order": switched in the same write
    // (edit() changes doc_ at once, so writeChainFromRows no longer re-sorts).
    if (!manualOrder()) edit([](IniDoc& d) { d.set("general", "order", "manual"); });
    chain_->setRows(rows);
    writeChainFromRows();
    return true;
}

QStringList Backend::lookWarnings(const QStringList& enabled) const {
    QStringList w;
    for (const auto& x : validateChain(enabled, cat_))
        // ReShade effects have no metadata, and providers (depth, motion) only
        // exist inside a running game: neither is a problem of the look itself.
        if (!x.contains(QLatin1String("no metadata")) && !x.contains(QLatin1String("unavailable provider"))) w << x;
    // "A should run before B" says the same as "B should run after A": keep the latter.
    static const QRegularExpression before(QStringLiteral("^(\\S+) should run before (\\S+)$"));
    for (qsizetype i = w.size() - 1; i >= 0; --i) {
        const auto m = before.match(w[i]);
        if (m.hasMatch() && w.contains(m.captured(2) + QStringLiteral(" should run after ") + m.captured(1))) w.removeAt(i);
    }
    return w;
}

QVariantMap Backend::orderWarnings(const QStringList& enabledOrder) const {
    std::vector<std::string> names = slist(enabledOrder);
    // longest names first, so "film_grain" is replaced before a "film" prefix could be
    QStringList byLen = enabledOrder;
    std::sort(byLen.begin(), byLen.end(), [](const QString& a, const QString& b) { return a.size() > b.size(); });
    auto pretty = [&](QString t) {
        for (const auto& n : byLen) {
            const QString title = qs(effectInfo(ss(n)).title);
            if (title == n) continue;
            t.replace(QRegularExpression(QStringLiteral("(?<![\\w:])") + QRegularExpression::escape(n) +
                                         QStringLiteral("(?![\\w])")),
                      title);
        }
        return t;
    };
    QVariantMap rows;
    QStringList other;
    for (const auto& x : lookWarnings(enabledOrder)) {
        const QString who = qs(orderWarningSubject(ss(x), names));
        if (who.isEmpty()) {
            other << pretty(x);
            continue;
        }
        QStringList l = rows.value(who).toStringList();
        l << pretty(x);
        rows.insert(who, l);
    }
    for (const auto& e : cat_.errors) other << e;
    if (cat_.sources.isEmpty()) other << QStringLiteral("Effect list (effects.json) not found: run `refrakt install`.");
    return {{QStringLiteral("rows"), rows}, {QStringLiteral("other"), other}};
}

void Backend::moveEffect(int from, int to) {
    if (!chain_->moveRow(from, to)) return;
    if (!manualOrder()) edit([](IniDoc& d) { d.set("general", "order", "manual"); });
    writeChainFromRows();
}

QVariantList Backend::effectCatalog() const {
    QVariantList out;
    QSet<QString> active;
    for (const auto& r : chain_->rows())
        if (r.enabled) active.insert(r.name);
    for (Category c : allCategories()) {
        QVariantList effs;
        for (const auto& m : cat_.list) {
            EffectInfo i = effectInfo(ss(m.name));
            if (i.category != c) continue;
            effs << QVariantMap{{"name", m.name},
                                {"title", qs(i.title)},
                                {"description", qs(i.description)},
                                {"active", active.contains(m.name)},
                                {"advanced", i.advanced}};
        }
        // ReShade effects in the look (not in effects.json)
        for (const auto& r : chain_->rows()) {
            if (cat_.find(r.name)) continue;
            EffectInfo i = effectInfo(ss(r.name));
            if (i.category != c) continue;
            effs << QVariantMap{{"name", r.name}, {"title", qs(i.title)}, {"description", qs(i.description)},
                                {"active", active.contains(r.name)}, {"advanced", false}};
        }
        if (effs.isEmpty()) continue;
        out << QVariantMap{{"title", qs(categoryTitle(c))}, {"effects", effs}};
    }
    return out;
}

// Every effect the user can switch on, by category, with the look's state.
// Only emits when something visible changed (slider edits keep the delegates).
void Backend::rebuildEffectGroups() {
    QHash<QString, const ChainModel::Row*> rows;
    for (const auto& r : chain_->rows()) rows.insert(r.name, &r);
    auto entry = [&](const QString& name, bool reshade) {
        const ChainModel::Row* r = rows.value(name, nullptr);
        const EffectMeta* m = cat_.find(name);
        const EffectInfo i = effectInfo(ss(name));
        const bool on = r && r->enabled;
        QString cost;
        if (on && r->costMs >= 0) cost = QStringLiteral("%1 ms").arg(r->costMs, 0, 'f', r->costMs < 1 ? 2 : 1);
        const EffectGate g = gateFor(name);
        return QVariantMap{{"name", name},
                           {"blocked", g.blocked},
                           {"gateBadge", qs(g.badge)},
                           {"gateNote", qs(g.note)},
                           {"title", qs(i.title)},
                           {"description", qs(i.description)},
                           {"active", on},
                           {"needsDepth", effectNeedsDepth(ss(name), m ? slist(m->needs) : std::vector<std::string>{})},
                           {"needsMotion", m && m->needs.contains(QStringLiteral("motion"))},
                           {"hasParams", m ? !m->params.isEmpty() : reshade},
                           {"costText", cost},
                           {"reshade", reshade}};
    };
    QVariantList out;
    QSet<QString> listed;
    for (Category c : allCategories()) {
        QVariantList effs;
        bool tools = c == Category::Tools;
        for (const auto& m : cat_.list) {
            const EffectInfo i = effectInfo(ss(m.name));
            if (i.category != c) continue;
            effs << entry(m.name, false);
            listed.insert(m.name);
        }
        if (c == Category::ReShade) {
            QStringList fx;
            for (const auto& r : chain_->rows())
                if (!cat_.find(r.name) && r.name.startsWith(QLatin1String("fx:"))) fx << r.name;
            for (const auto& n : fxAll_)
                if (!fx.contains(n)) fx << n;
            for (const auto& n : fx) {
                effs << entry(n, true);
                listed.insert(n);
            }
            out << QVariantMap{{"title", qs(categoryTitle(c))}, {"tools", false}, {"reshade", true}, {"effects", effs}};
            continue;
        }
        if (effs.isEmpty()) continue;
        out << QVariantMap{{"title", qs(categoryTitle(c))}, {"tools", tools}, {"reshade", false}, {"effects", effs}};
    }
    // Names in the look that nothing knows (typos, removed shaders): shown so they can be switched off.
    QVariantList unknown;
    for (const auto& r : chain_->rows())
        if (!listed.contains(r.name)) unknown << entry(r.name, false);
    if (!unknown.isEmpty())
        out.prepend(QVariantMap{{"title", QStringLiteral("Not available")}, {"tools", false}, {"reshade", false},
                                {"effects", unknown}});
    QVariantList en;
    double total = 0;
    bool anyCost = false;
    for (const auto& r : chain_->rows()) {
        if (!r.enabled) continue;
        en << entry(r.name, r.name.startsWith(QLatin1String("fx:")) && !cat_.find(r.name));
        if (r.costMs >= 0) {
            total += r.costMs;
            anyCost = true;
        }
    }
    const QString cost = anyCost ? QStringLiteral("%1 ms").arg(total, 0, 'f', total < 1 ? 2 : 1) : QString();
    if (out == effectGroups_ && en == enabledEffects_ && cost == enabledCost_) return;
    effectGroups_ = out;
    enabledEffects_ = en;
    enabledCost_ = cost;
    emit effectsChanged();
}

void Backend::relistReshadeEffects() {
    fxListed_ = false;
    fxAll_.clear();
    listReshadeEffects();
}

void Backend::listReshadeEffects() {
    if (fxListed_) return;
    runCli({QStringLiteral("fx"), QStringLiteral("list")}, [this](int code, const QByteArray& out, const QByteArray&) {
        fxListed_ = true;
        if (code == 0)
            for (const QByteArray& l : out.split('\n')) {
                const QString n = QString::fromUtf8(l).trimmed();
                if (n.startsWith(QLatin1String("fx:"))) fxAll_ << n;
            }
        fxAll_.removeDuplicates();
        effectGroups_.clear();
        rebuildEffectGroups();
        emit effectsChanged();
    }, 60000);
}

void Backend::refreshDepthModel() {
    runCli({QStringLiteral("depth-model"), QStringLiteral("--json")},
           [this](int code, const QByteArray& out, const QByteArray&) {
               depthModel_ = code == 0 ? QJsonDocument::fromJson(out).object().toVariantMap() : QVariantMap{};
               emit depthModelChanged();
           }, 20000);
}

void Backend::setDepthModel(const QString& key) {
    if (!settingAvailable(QStringLiteral("depth_model"))) {  // `refrakt depth-model` refuses too
        emit toast(qs(settingUnavailableText("depth_model", caps_)), true);
        return;
    }
    setBusy(QStringLiteral("Switching the depth model…"));
    runCli({QStringLiteral("depth-model"), key}, [this](int code, const QByteArray&, const QByteArray& err) {
        setBusy({});
        if (code != 0)
            emit toast(QStringLiteral("Could not switch the depth model: ") + QString::fromUtf8(err).trimmed(), true);
        else
            emit toast(QStringLiteral("Depth model switched; the depth service restarts (a second without depth)."), false);
        refreshDepthModel();
    }, 60000);
}

// ---- params -------------------------------------------------------------------------

// refrakt-fx-check: $REFRAKT_FX_CHECK, PATH, the installed copy, a build tree next to us.
static QString fxChecker() {
    const QString env = qEnvironmentVariable("REFRAKT_FX_CHECK");
    if (!env.isEmpty()) return env;
    const QString onPath = QStandardPaths::findExecutable(QStringLiteral("refrakt-fx-check"));
    if (!onPath.isEmpty()) return onPath;
    const QString app = QCoreApplication::applicationDirPath();
    for (const QString& c : {QDir::homePath() + QStringLiteral("/.local/lib/refrakt/refrakt-fx-check"),
                             app + QStringLiteral("/refrakt-fx-check"),
                             app + QStringLiteral("/../lib/refrakt/refrakt-fx-check"),
                             app + QStringLiteral("/../fx/refrakt-fx-check")})
        if (QFileInfo(c).isExecutable()) return c;
    return {};
}

const QList<ParamMeta>* Backend::paramList(const QString& effect) const {
    if (const EffectMeta* m = cat_.find(effect)) return &m->params;
    if (!effect.startsWith(QLatin1String("fx:"))) return nullptr;
    auto it = fxParams_.find(effect);
    if (it != fxParams_.end()) return &*it;
    QList<ParamMeta> list;
    const QString chk = fxChecker();
    if (!chk.isEmpty()) {
        QStringList args{QStringLiteral("--params"), effect};
        if (auto dir = doc_.get("fx", "shader_dir"); dir && !dir->empty()) {
            QString d = qs(*dir);
            if (d.startsWith(QLatin1String("~/"))) d = QDir::homePath() + d.mid(1);
            args << d;
        }
        QProcess p;
        p.start(chk, args);
        if (p.waitForFinished(20000) && p.exitStatus() == QProcess::NormalExit && p.exitCode() == 0) {
            for (const QJsonValue& v : QJsonDocument::fromJson(p.readAllStandardOutput()).array()) {
                const QJsonObject o = v.toObject();
                ParamMeta pm;
                pm.name = o.value(QLatin1String("name")).toString();
                pm.label = o.value(QLatin1String("label")).toString();
                pm.type = o.value(QLatin1String("type")).toString(QStringLiteral("Float"));
                if (pm.type == QLatin1String("Color")) pm.type = QStringLiteral("Float");
                pm.def = o.value(QLatin1String("default")).toDouble();
                pm.min = o.value(QLatin1String("min")).toDouble();
                pm.max = o.value(QLatin1String("max")).toDouble(1);
                if (!pm.name.isEmpty()) list << pm;
            }
        } else if (p.state() != QProcess::NotRunning) {
            p.kill();
            p.waitForFinished(1000);
        }
    }
    return &*fxParams_.insert(effect, list);
}

QVariantList Backend::params(const QString& effect) const {
    QVariantList out;
    const QList<ParamMeta>* list = paramList(effect);
    if (!list) return out;
    const std::string sec = effSection(effect);
    // The parameter that requests optional depth (sharpen start_depth) does nothing without it.
    const EffectMeta* em = cat_.find(effect);
    const QString depthGate = em && em->optionalNeeds.contains(QStringLiteral("depth")) && !caps_.aiDepth &&
                                      panelMode() != QLatin1String("inject")
                                  ? em->optionalNeeds.value(QStringLiteral("depth"))
                                  : QString();
    for (const ParamMeta& p : *list) {
        double cur = p.def;
        bool set = false;
        if (auto v = doc_.get(sec, ss(p.name))) {
            set = true;
            if (*v == "true") cur = 1;
            else if (*v == "false") cur = 0;
            else cur = parseNumber(*v, p.def);
        }
        const bool isInt = p.type == QLatin1String("Int");
        const bool isBool = p.type == QLatin1String("Bool");
        double lo = p.min, hi = p.max > p.min ? p.max : p.min + 1;
        double step = sliderStep(lo, hi, isInt || isBool);
        out << QVariantMap{{"key", p.name},
                           {"label", p.label.isEmpty() ? p.name : p.label},
                           {"isBool", isBool},
                           {"isInt", isInt},
                           {"min", lo},
                           {"max", hi},
                           {"def", p.def},
                           {"value", cur},
                           {"step", step},
                           {"changed", set && std::fabs(cur - p.def) > step * 0.01},
                           {"desc", p.desc},
                           {"help", p.help},
                           {"unit", p.unit},
                           {"scale", p.scale},
                           {"group", p.group},
                           {"choices", p.choices},
                           {"unavailable", !depthGate.isEmpty() && p.name == depthGate
                                               ? QStringLiteral("Needs AI depth (Overlay mode): ") +
                                                     qs(caps_.aiDepthReason.empty() ? std::string(kAiDepthNoGpu)
                                                                                    : caps_.aiDepthReason) +
                                                     QLatin1Char('.')
                                               : QString()}};
    }
    return out;
}

QString Backend::effectHelp(const QString& effect) const {
    const EffectMeta* m = cat_.find(effect);
    return m ? m->help : QString();
}

void Backend::setParam(const QString& effect, const QString& key, double value) {
    const QList<ParamMeta>* list = paramList(effect);
    QString text;
    double step = 0.0001;
    bool isBool = false, isInt = false;
    if (list)
        for (const auto& p : *list)
            if (p.name == key) {
                isBool = p.type == QLatin1String("Bool");
                isInt = p.type == QLatin1String("Int");
                step = sliderStep(p.min, p.max, isInt || isBool);
            }
    if (isBool) text = value >= 0.5 ? QStringLiteral("1") : QStringLiteral("0");
    else if (isInt) text = QString::number(std::lround(value));
    else text = qs(refrakt::panel::formatValue(std::round(value / step) * step, step / 10));
    std::string sec = effSection(effect), k = ss(key), v = ss(text);
    edit([sec, k, v](IniDoc& d) { d.set(sec, k, v); });
}

void Backend::resetParam(const QString& effect, const QString& key) {
    std::string sec = effSection(effect), k = ss(key);
    edit([sec, k](IniDoc& d) { d.remove(sec, k); }, true);
}

void Backend::resetEffect(const QString& effect) {
    std::string sec = effSection(effect);
    edit([sec](IniDoc& d) { d.removeSection(sec); }, true);
    emit toast(QStringLiteral("%1 reset to defaults").arg(qs(effectInfo(ss(effect)).title)), false);
}

QString Backend::formatValue(double v, double step) const { return qs(refrakt::panel::formatValue(v, step)); }

// ---- presets ------------------------------------------------------------------------

static std::string presetText(const std::string& name) {
    std::string t;
    // built-ins first, as loadAnyPreset: a user file never shadows one
    for (const auto& d : systemPresetsDirs())
        if (readFile(d + "/" + name + ".ini", &t)) return t;
    if (readFile(presetsDir() + "/" + name + ".ini", &t)) return t;
    return {};
}

static QStringList missingList(const PresetAvailability& a, const std::string& name) {
    QStringList out;
    auto it = a.missing.find(name);
    if (it != a.missing.end())
        for (const auto& m : it->second) out << qs(m);
    return out;
}

void Backend::refreshPresetAvailability() {
    runCli({QStringLiteral("preset"), QStringLiteral("list"), QStringLiteral("--json"), QStringLiteral("--all")},
           [this](int code, const QByteArray& out, const QByteArray&) {
               PresetAvailability a;
               const QJsonDocument d = QJsonDocument::fromJson(out);
               if (code == 0 && d.isArray()) {
                   a.known = true;
                   for (const auto& v : d.array()) {
                       const QJsonObject o = v.toObject();
                       std::vector<std::string> miss;
                       for (const auto& m : o.value(QStringLiteral("missing")).toArray())
                           miss.push_back(ss(m.toString()));
                       a.missing[ss(o.value(QStringLiteral("name")).toString())] = std::move(miss);
                   }
               }
               presetAvail_ = std::move(a);  // CLI failed: known=false, everything shown
               refreshPresets();
           }, 60000);
}

void Backend::refreshPresets() {
    QVariantList out;
    const auto user = listPresets();
    const std::string current = ss(currentPreset());
    const std::string stored = doc_.get("panel", "preset", "");
    // (after the CLI availability answer: by then the window listens for toasts)
    if (!retiredNoteShown_ && presetAvail_.known && current != stored) {
        retiredNoteShown_ = true;
        emit toast(QStringLiteral("The %1 look was merged into %2.").arg(qs(stored), qs(current)), false);
    }
    for (const auto& n : listAllPresets()) {
        if (!presetVisible(presetAvail_, n, current)) continue;
        PresetSummary s = summarizePreset(presetText(n));
        bool shipped = false;
        for (const auto& d : systemPresetsDirs())
            if (loadPreset(n, d)) shipped = true;
        // a user file under a built-in's name is ignored: built-ins are read-only
        bool isUser = !shipped && std::find(user.begin(), user.end(), n) != user.end();
        bool isDebug = hiddenPreset(n);
        out << QVariantMap{{"name", qs(n)},
                           {"user", isUser},
                           {"shipped", shipped},
                           {"description", qs(s.description)},
                           {"cost", qs(costLabel(s.cost1080))},
                           {"cost1080", s.cost1080},
                           {"cost4k", s.cost4k},
                           {"needsDepth", s.needsDepth},
                           {"missing", missingList(presetAvail_, n)},
                           {"advanced", isDebug}};
    }
    presets_ = out;
    emit presetsChanged();
}

QVariantMap Backend::presetInfo(const QString& name) const {
    for (const auto& v : presets_) {
        QVariantMap m = v.toMap();
        if (m.value("name").toString() == name) return m;
    }
    return {};
}

QString Backend::currentPreset() const {
    // A merged built-in (Photoreal, Realism, ...) shows as its replacement,
    // unless the user has an own preset of that name. The config is not edited:
    // the chain stays as it was until a look is chosen ("modified" until then).
    const std::string n = doc_.get("panel", "preset", "");
    const std::string t = retiredPresetTarget(n);
    if (!t.empty()) {
        const auto user = listPresets();
        if (std::find(user.begin(), user.end(), n) == user.end()) return qs(t);
    }
    return qs(n);
}

bool Backend::presetModified() const {
    const QString cur = currentPreset();
    if (cur.isEmpty()) return false;
    auto p = loadAnyPreset(ss(cur));
    if (!p) return false;
    if (refrakt::panel::presetChain(*p, presetEnabled(cur, *p)) != splitList(doc_.get("general", "chain", "")))
        return true;
    for (const auto& sec : p->sections())
        if (sec.rfind("effect.", 0) == 0)
            for (const auto& k : p->keys(sec))
                if (p->get(sec, k) != doc_.get(sec, k)) return true;
    for (const auto& sec : doc_.sections())
        if (sec.rfind("effect.", 0) == 0)
            for (const auto& k : doc_.keys(sec))
                if (!p->get(sec, k)) return true;
    return false;
}

refrakt::panel::OptionCaps Backend::optionCaps() const {
    refrakt::panel::OptionCaps c;
    if (!caps_.known) return c;  // unknown: everything offered
    // AI depth on this GPU, or the game's own depth in Inject mode
    c.depth = caps_.aiDepth || panelMode() == QLatin1String("inject");
    c.nvidia = caps_.nvidia;
    c.dlss5 = caps_.nvidia && caps_.dlss5;
    return c;
}

std::set<std::string> Backend::presetEnabled(const QString& name, const IniDoc& preset,
                                             const std::vector<std::string>& with) const {
    return refrakt::panel::enabledOptions(refrakt::panel::presetOptions(preset),
                                          doc_.get("panel", "options." + ss(name)), optionCaps(), with);
}

QVariantList Backend::presetOptions(const QString& name) const {
    QVariantList out;
    auto p = loadAnyPreset(ss(name));
    if (!p) return out;
    const auto opts = refrakt::panel::presetOptions(*p);
    const auto on = presetEnabled(name, *p);
    const int h = live_ && stats_.height > 0 ? stats_.height : 0;
    for (const auto& o : opts) {
        const std::string why = refrakt::panel::optionUnavailableReason(o, optionCaps());
        const double ms = refrakt::panel::costForHeight(o.costs, h);
        out << QVariantMap{{"id", qs(o.id)},
                           {"label", qs(o.label)},
                           {"cost", ms < 0 ? QString() : QStringLiteral("\u2248%1 ms").arg(ms, 0, 'g', 3)},
                           {"costMs", ms},
                           {"available", why.empty()},
                           {"reason", qs(why)},
                           {"enabled", on.count(o.id) > 0}};
    }
    return out;
}

bool Backend::presetAsk(const QString& name) const { return doc_.getBool("panel", "ask." + ss(name), true); }

void Backend::setPresetOptions(const QString& name, const QStringList& enabled, bool dontAsk) {
    auto p = loadAnyPreset(ss(name));
    if (!p) return;
    const std::string n = ss(name);
    std::string list;
    for (const auto& e : enabled) list += (list.empty() ? "" : ", ") + ss(e);
    const bool current = currentPreset() == name;
    IniDoc preset = *p;
    edit([preset, n, list, dontAsk, current](IniDoc& d) {
        d.set("panel", "options." + n, list);
        if (dontAsk)
            d.set("panel", "ask." + n, "false");
        else
            d.remove("panel", "ask." + n);
        if (!current) return;
        // only the chain changes: tweaks to the look's settings stay
        std::set<std::string> on;
        for (const auto& e : splitList(list)) on.insert(e);
        std::string v;
        for (const auto& e : refrakt::panel::presetChain(preset, on)) {
            v += (v.empty() ? "" : ", ") + e;
            const std::string sec = "effect." + e;
            if (!d.hasSection(sec))
                for (const auto& k : preset.keys(sec)) d.set(sec, k, *preset.get(sec, k));
        }
        d.set("general", "chain", v);
    }, true);
    if (current) rebuildChain();
}

void Backend::applyPreset(const QString& requested) {
    // A merged look (Cinematic-GI, Realism-DLSS5) is its base look with that part on.
    QString name = requested;
    std::vector<std::string> with;
    const std::string target = retiredPresetTarget(ss(requested));
    if (!target.empty()) {
        const auto user = listPresets();
        if (std::find(user.begin(), user.end(), ss(requested)) == user.end()) {
            name = qs(target);
            with = refrakt::panel::retiredPresetOptions(ss(requested));
        }
    }
    auto p = loadAnyPreset(ss(name));
    if (!p) {
        emit toast(QStringLiteral("Could not read the preset \"%1\".").arg(name), true);
        return;
    }
    IniDoc preset = *p;
    std::string n = ss(name);
    const auto opts = refrakt::panel::presetOptions(preset);
    const bool hasOptions = !opts.empty();
    const std::set<std::string> on = presetEnabled(name, preset, with);
    std::string remember;
    for (const auto& o : opts)
        if (on.count(o.id)) remember += (remember.empty() ? "" : ", ") + o.id;
    const bool rememberIt = !with.empty();
    edit([preset, n, on, remember, rememberIt](IniDoc& d) {
        refrakt::panel::applyPreset(d, preset, on);
        if (rememberIt) d.set("panel", "options." + n, remember);
        // Choosing a look means "show me this look": effects on. Switching them
        // off afterwards (status strip) stays off until the next look is chosen.
        d.set("general", "enabled", "true");
        d.set("panel", "preset", n);
        d.remove("panel", "rows");
    }, true);
    rebuildChain();
    emit toast(QStringLiteral("Look: %1").arg(name), false);
    if (hasOptions && presetAsk(name)) emit presetOptionsRequested(name);
}

QVariantMap Backend::checkSaveName(const QString& name) const {
    const SaveCheck c = refrakt::panel::checkSaveName(ss(name), listPresets(), builtinPresets());
    return {{"ok", c.ok}, {"overwrite", c.overwrite}, {"message", qs(c.message)}};
}

QString Backend::defaultSaveName() const {
    const std::string cur = ss(currentPreset());
    return qs(refrakt::panel::defaultSaveName(cur, !builtinMatch(cur, builtinPresets()).empty()));
}

bool Backend::savePreset(const QString& name) {
    flush();
    QString n = name.trimmed();
    const auto builtins = builtinPresets();
    const SaveCheck c = refrakt::panel::checkSaveName(ss(n), listPresets(), builtins);
    if (!c.ok) {  // the dialog already shows why; built-ins are never written
        emit toast(c.message.empty() ? QStringLiteral("Type a name for the look.") : qs(c.message), true);
        return false;
    }
    if (!saveUserPreset(doc_, ss(n), builtins)) {
        emit toast(QStringLiteral("Could not write the preset to %1.").arg(presetsDirQ()), true);
        return false;
    }
    std::string nn = ss(n);
    edit([nn](IniDoc& d) { d.set("panel", "preset", nn); }, true);
    refreshPresets();
    refreshPresetAvailability();
    emit toast(c.overwrite ? QStringLiteral("Replaced \"%1\"").arg(qs(c.existing))
                           : QStringLiteral("Saved as \"%1\"").arg(n), false);
    return true;
}

void Backend::deletePreset(const QString& name) {
    if (!builtinMatch(ss(name), builtinPresets()).empty() || !refrakt::panel::deletePreset(ss(name))) {
        emit toast(QStringLiteral("Built-in looks cannot be deleted."), true);
        return;
    }
    if (currentPreset() == name) edit([](IniDoc& d) { d.remove("panel", "preset"); }, true);
    refreshPresets();
    emit toast(QStringLiteral("Deleted \"%1\"").arg(name), false);
}

// ---- CLI ----------------------------------------------------------------------------

void Backend::setBusy(const QString& t) {
    busyText_ = t;
    emit busyChanged();
}

void Backend::runCli(const QStringList& args, std::function<void(int, const QByteArray&, const QByteArray&)> done,
                     int timeoutMs) {
    const QString exe = refraktExe();
    if (exe.isEmpty()) {
        done(-1, {}, "The refrakt command was not found. Run `refrakt install` from the source folder.");
        return;
    }
    auto* p = new QProcess(this);
    auto* timer = new QTimer(p);
    timer->setSingleShot(true);
    connect(timer, &QTimer::timeout, p, [p] { p->kill(); });
    connect(p, &QProcess::finished, this, [p, done](int code, QProcess::ExitStatus st) {
        done(st == QProcess::NormalExit ? code : -1, p->readAllStandardOutput(), p->readAllStandardError());
        p->deleteLater();
    });
    connect(p, &QProcess::errorOccurred, this, [p, done](QProcess::ProcessError e) {
        if (e != QProcess::FailedToStart) return;
        done(-1, {}, "Could not start the refrakt command.");
        p->deleteLater();
    });
    p->start(exe, args);
    timer->start(timeoutMs);
}

static QString lastLine(const QByteArray& err) {
    QStringList l = QString::fromLocal8Bit(err).trimmed().split(QLatin1Char('\n'), Qt::SkipEmptyParts);
    QString s = l.isEmpty() ? QString() : l.last().trimmed();
    if (s.startsWith(QLatin1String("refrakt: "))) s = s.mid(9);
    return s;
}

void Backend::importReshade(const QString& fileOrUrl) {
    const QString f = localPath(fileOrUrl);
    if (f.isEmpty()) return;
    flush();
    setBusy(QStringLiteral("Importing %1…").arg(QFileInfo(f).fileName()));
    runCli({QStringLiteral("preset"), QStringLiteral("import"), f, QStringLiteral("--apply")},
           [this, f](int code, const QByteArray& out, const QByteArray& err) {
               setBusy({});
               if (code != 0) {
                   QString why = lastLine(err);
                   emit toast(QStringLiteral("Import failed: %1").arg(why.isEmpty() ? QStringLiteral("unknown error") : why), true);
                   return;
               }
               reloadAll();
               refreshPresetAvailability();
               QString name = QFileInfo(f).completeBaseName();
               for (const QString& l : QString::fromLocal8Bit(out).split(QLatin1Char('\n')))
                   if (l.contains(QLatin1String("preset ")) && l.contains(QLatin1Char('"')))
                       name = l.section(QLatin1Char('"'), 1, 1);
               std::string n = ss(name);
               if (loadAnyPreset(n)) edit([n](IniDoc& d) { d.set("panel", "preset", n); }, true);
               emit toast(QStringLiteral("Imported ReShade preset \"%1\"").arg(name), false);
           });
}

void Backend::updateShaders() {
    setBusy(QStringLiteral("Updating shaders…"));
    runCli({QStringLiteral("shaders"), QStringLiteral("update")},
           [this](int code, const QByteArray& out, const QByteArray& err) {
               setBusy({});
               if (code != 0) {
                   QString why = lastLine(err);
                   emit toast(QStringLiteral("Shader update failed: %1. Check your internet connection.")
                                  .arg(why.isEmpty() ? QStringLiteral("unknown error") : why), true);
                   return;
               }
               QString msg = QString::fromLocal8Bit(out).trimmed().section(QLatin1Char('\n'), -1);
               emit toast(msg.isEmpty() ? QStringLiteral("Shaders are up to date") : msg, false);
               reloadAll();
               relistReshadeEffects();       // new .fx techniques show up without a panel restart
               refreshPresetAvailability();  // newly fetched effects unhide their presets
           }, 300000);
}

void Backend::refreshAuthorPacks() {
    runCli({QStringLiteral("shaders"), QStringLiteral("list"), QStringLiteral("--json")},
           [this](int, const QByteArray& out, const QByteArray&) {
               QVariantList packs;
               const QJsonDocument d = QJsonDocument::fromJson(out);
               for (const QJsonValue& v : d.array()) {
                   const QJsonObject o = v.toObject();
                   if (o.value(QStringLiteral("tier")).toString() == QStringLiteral("author"))
                       packs.append(o.toVariantMap());
               }
               authorPacks_ = packs;
               emit authorPacksChanged();
           });
}

void Backend::fetchAuthorPack(const QString& pack) {
    // Only called after the panel showed the pack's notice and the user confirmed it.
    setBusy(QStringLiteral("Downloading %1 from its author…").arg(pack));
    runCli({QStringLiteral("shaders"), QStringLiteral("update"), pack, QStringLiteral("--accept-licence")},
           [this, pack](int code, const QByteArray&, const QByteArray& err) {
               setBusy({});
               if (code != 0) {
                   QString why = lastLine(err);
                   emit toast(QStringLiteral("Could not fetch %1: %2").arg(pack, why.isEmpty() ? QStringLiteral("unknown error") : why), true);
               } else {
                   emit toast(QStringLiteral("%1 installed for your personal use").arg(pack), false);
               }
               refreshAuthorPacks();
               reloadAll();
               relistReshadeEffects();
           }, 300000);
}

void Backend::refreshDlss5() {
    runCli({QStringLiteral("dlss5"), QStringLiteral("status"), QStringLiteral("--json")},
           [this](int, const QByteArray& out, const QByteArray& err) {
               QJsonDocument d = QJsonDocument::fromJson(out);
               if (d.isObject()) {
                   dlss5_ = d.object().toVariantMap();
               } else {
                   QString why = lastLine(err);
                   dlss5_ = QVariantMap{{"state", "unknown"},
                                        {"message", why.isEmpty() ? QStringLiteral("DLSS5 status unavailable.") : why}};
               }
               emit dlss5Changed();
           }, 10000);
}

void Backend::refreshNvFiles() {
    runCli({QStringLiteral("nvidia-files"), QStringLiteral("status"), QStringLiteral("--json")},
           [this](int, const QByteArray& out, const QByteArray&) {
               QJsonDocument d = QJsonDocument::fromJson(out);
               nvFiles_ = d.isObject() ? d.object().toVariantMap() : QVariantMap{};
               emit nvFilesChanged();
           }, 10000);
}

// ---- games ---------------------------------------------------------------------------

void Backend::loadGamesJson(const QByteArray& json, bool fromCache) {
    QJsonParseError pe{};
    QJsonDocument d = QJsonDocument::fromJson(json, &pe);
    if (!d.isObject()) {
        if (!fromCache) gamesError_ = QStringLiteral("The game list could not be read (%1).").arg(pe.errorString());
        emit gamesChanged();
        return;
    }
    games_ = d.object().value(QStringLiteral("games")).toArray().toVariantList();
    if (!fromCache) gamesError_.clear();
    pollStats();  // game name may resolve now
    emit gamesChanged();
    updateHints();
}

void Backend::refreshGames() {
    if (gamesLoading_) return;
    if (!gamesJsonFile_.isEmpty()) {
        QFile f(gamesJsonFile_);
        if (f.open(QIODevice::ReadOnly)) loadGamesJson(f.readAll(), false);
        return;
    }
    gamesLoading_ = true;
    emit gamesChanged();
    runCli({QStringLiteral("games"), QStringLiteral("list"), QStringLiteral("--json")},
           [this](int code, const QByteArray& out, const QByteArray& err) {
               gamesLoading_ = false;
               if (code != 0 && out.trimmed().isEmpty()) {
                   QString why = lastLine(err);
                   gamesError_ = why.isEmpty() ? QStringLiteral("Looking for games failed.") : why;
                   emit gamesChanged();
                   return;
               }
               loadGamesJson(out, false);
               QSaveFile c(gamesCachePath());
               QDir().mkpath(QFileInfo(gamesCachePath()).path());
               if (c.open(QIODevice::WriteOnly)) {
                   c.write(out);
                   c.commit();
               }
           }, 60000);
}

QVariantMap Backend::game(const QString& id) const {
    for (const auto& g : games_) {
        QVariantMap m = g.toMap();
        if (m.value("id").toString() == id) return m;
    }
    return {};
}

void Backend::updateGameLocal(const QString& id, const QString& key, const QVariant& v) {
    for (auto& g : games_) {
        QVariantMap m = g.toMap();
        if (m.value("id").toString() != id) continue;
        m.insert(key, v);
        m.insert("remembered", true);
        g = m;
    }
    emit gamesChanged();
}

void Backend::setGameMode(const QString& id, const QString& mode) {
    QVariantMap g = game(id);
    if (mode == QLatin1String("inject") && !g.value("inject").toMap().value("allowed", true).toBool()) {
        emit toast(QStringLiteral("Inject is not allowed for this game: %1")
                       .arg(g.value("inject").toMap().value("reason").toString()), true);
        return;
    }
    updateGameLocal(id, "mode", mode);
    if (!gamesJsonFile_.isEmpty()) return;
    runCli({QStringLiteral("games"), QStringLiteral("set"), id, QStringLiteral("--mode"), mode},
           [this](int code, const QByteArray&, const QByteArray& err) {
               if (code != 0) emit toast(QStringLiteral("Could not save the mode: %1").arg(lastLine(err)), true);
           });
}

void Backend::setGamePreset(const QString& id, const QString& preset) {
    updateGameLocal(id, "preset", preset);
    if (!gamesJsonFile_.isEmpty()) return;
    runCli({QStringLiteral("games"), QStringLiteral("set"), id, QStringLiteral("--preset"), preset},
           [this](int code, const QByteArray&, const QByteArray& err) {
               if (code != 0) emit toast(QStringLiteral("Could not save the look: %1").arg(lastLine(err)), true);
           });
}

void Backend::addGame(const QString& pathOrUrl) {
    const QString p = localPath(pathOrUrl);
    if (p.isEmpty()) return;
    setBusy(QStringLiteral("Looking at %1…").arg(QFileInfo(p).fileName()));
    runCli({QStringLiteral("games"), QStringLiteral("add"), p, QStringLiteral("--json")},
           [this](int code, const QByteArray& out, const QByteArray& err) {
               setBusy({});
               QJsonDocument d = QJsonDocument::fromJson(out);
               if (code != 0 || !d.isObject()) {
                   QString why = lastLine(err);
                   emit toast(why.isEmpty() ? QStringLiteral("No game executable found there.") : why, true);
                   return;
               }
               QVariantMap g = d.object().toVariantMap();
               const QString id = g.value("id").toString();
               bool found = false;
               for (auto& x : games_)
                   if (x.toMap().value("id").toString() == id) {
                       x = g;
                       found = true;
                   }
               if (!found) games_.prepend(g);
               emit gamesChanged();
               emit toast(QStringLiteral("Added %1").arg(g.value("name").toString()), false);
               emit gameAdded(id);
           });
}

void Backend::removeGame(const QString& id) {
    runCli({QStringLiteral("games"), QStringLiteral("remove"), id}, [this, id](int code, const QByteArray&, const QByteArray& err) {
        if (code != 0) {
            emit toast(QStringLiteral("Could not remove it: %1").arg(lastLine(err)), true);
            return;
        }
        for (int i = static_cast<int>(games_.size()) - 1; i >= 0; --i)
            if (games_[i].toMap().value("id").toString() == id && games_[i].toMap().value("source") == QLatin1String("custom"))
                games_.removeAt(i);
        emit gamesChanged();
        refreshGames();
    });
}

bool Backend::play(const QString& id) {
    QVariantMap g = game(id);
    QStringList cmd = g.value("play_command").toStringList();
    if (cmd.isEmpty()) {
        emit toast(QStringLiteral("Don't know how to start this game."), true);
        return false;
    }
    flush();
    const QString prog = cmd.takeFirst();
    if (!QProcess::startDetached(prog, cmd)) {
        emit toast(QStringLiteral("Could not start %1.").arg(prog), true);
        return false;
    }
    emit toast(QStringLiteral("Starting %1…").arg(g.value("name").toString()), false);
    return true;
}

// ---- live stats ----------------------------------------------------------------------

QString Backend::modeTitle() const { return live_ ? qs(refrakt::panel::modeTitle(ss(stats_.mode))) : QString(); }

QString Backend::resolution() const {
    return live_ && stats_.width > 0 ? QStringLiteral("%1×%2").arg(stats_.width).arg(stats_.height) : QString();
}

static bool pidAlive(qint64 pid) { return pid > 0 && QFileInfo::exists(QStringLiteral("/proc/%1").arg(pid)); }

QString Backend::panelMode() const {
    return qs(refrakt::panel::panelMode(ss(stats_.mode), live_, ss(modeOverride_)));
}

bool Backend::settingVisible(const QString& setting) const {
    return refrakt::panel::settingVisible(ss(setting), ss(panelMode()));
}

// Inject: the game's depth (the AI model is only a fallback), so depth effects
// run whatever the AI switch says. Overlay / idle: the AI switch decides.
bool Backend::depthUsable() const {
    return panelMode() == QLatin1String("inject") || (aiDepth() && caps_.aiDepth);
}

// Inject: engine motion when the game gives it (engine-reproject), else the
// estimated switch decides, as in Overlay mode.
bool Backend::motionUsable() const {
    return motionVectors() || (live_ && stats_.motionSource == QLatin1String("engine"));
}

void Backend::pollStats() {
    StatsSnapshot s;
    if (!statsFile_.isEmpty()) {  // fixture (tests): always live
        QFile f(statsFile_);
        if (f.open(QIODevice::ReadOnly)) s = parseStatsJson(f.readAll());
        s.ageMs = 0;
    } else {
        s = readStats();
    }
    // Capture/background instances (REFRAKT_BACKGROUND=1) normally write elsewhere
    // (REFRAKT_STATS_DIR); an older one writing here is ignored, never shown as the game.
    const bool nowLive = s.valid && !s.background && s.ageMs >= 0 && s.ageMs <= 5000;
    const bool passesChanged = s.passes != stats_.passes || nowLive != live_;
    stats_ = s;
    live_ = nowLive;

    // Game name: session.json (written by refrakt play/run/inject), else the
    // per-game profile id matched against the game list.
    QString name, sid;
    QFile sf(QFileInfo(statsPath()).path() + QStringLiteral("/session.json"));
    if (live_ && sf.open(QIODevice::ReadOnly)) {
        QJsonObject o = QJsonDocument::fromJson(sf.readAll()).object();
        if (o.value(QStringLiteral("background")).toBool(false)) o = QJsonObject();
        if (pidAlive(static_cast<qint64>(o.value(QStringLiteral("pid")).toDouble())))
            name = o.value(QStringLiteral("name")).toString();
        sid = o.value(QStringLiteral("id")).toString();
        if (name.isEmpty()) name = game(sid).value("name").toString();
    }
    if (live_ && !s.profile.isEmpty() && (sid.isEmpty() || name.isEmpty())) {
        QString pid = QFileInfo(s.profile).completeBaseName();
        if (sid.isEmpty()) sid = pid;
        if (name.isEmpty()) name = game(pid).value("name").toString();
        if (name.isEmpty()) name = pid;
    }
    sessionGameId_ = live_ ? sid : QString();
    if (live_ && name.isEmpty()) name = QStringLiteral("Game running");
    gameName_ = live_ ? name : QString();

    QStringList w;
    if (live_)
        for (const auto& x : s.warnings)
            // Injector: the game's own depth runs; "AI depth off" is not a problem there.
            if (!(s.mode == QLatin1String("injector") && x.contains(QLatin1String("AI depth"), Qt::CaseInsensitive)))
                w << x;
    for (const auto& x : chainWarnings_)
        if (!w.contains(x)) w << x;
    warnings_ = w;

    if (passesChanged) {
        QHash<QString, double> ms;
        if (live_)
            for (const auto& p : s.passes) ms.insert(p.first, p.second);
        chain_->setCosts(ms);
    }
    updateStatus();
}

void Backend::updateStatus() {
    bool needsDepth = false, needsMotion = false;
    for (const auto& r : chain_->rows()) {
        if (!r.enabled) continue;
        const EffectMeta* m = cat_.find(r.name);
        if (effectNeedsDepth(ss(r.name), m ? slist(m->needs) : std::vector<std::string>{})) needsDepth = true;
        if (m && m->needs.contains(QStringLiteral("motion"))) needsMotion = true;
    }
    needsDepth_ = needsDepth;
    needsMotion_ = needsMotion;
    const std::string mode = live_ ? ss(stats_.mode) : std::string();
    const bool depthd = QFileInfo::exists(runtimeDir() + QStringLiteral("/depthd.sock"));
    DepthStatus ds = depthStatus(mode, ss(stats_.depthSource), needsDepth, depthd, aiDepth() && caps_.aiDepth,
                                 slist(stats_.warnings));
    if (!caps_.aiDepth && mode != "injector" && ds.detail.find("AI depth is off") != std::string::npos)
        ds.detail = std::string(caps_.aiDepthSlow ? "AI depth off (slow on this GPU): depth effects are skipped"
                                                  : "AI depth unavailable on this GPU: depth effects are skipped");
    depthSource_ = qs(ds.source);
    depthOk_ = ds.ok;
    depthDetail_ = qs(ds.detail);
    MotionStatus ms = motionStatus(mode, ss(stats_.motionSource), needsMotion, motionVectors());
    motionSource_ = qs(ms.source);
    motionOk_ = ms.ok;
    motionDetail_ = qs(ms.detail);
    updateHints();
    if (panelMode() != gateMode_) {  // the AI-depth gate depends on the mode
        gateMode_ = panelMode();
        rebuildEffectGroups();
    }
    emit statsChanged();
}

// ---- GPU capabilities ------------------------------------------------------------

QVariantMap Backend::gpu() const {
    return {{"known", caps_.known},          {"vendor", qs(caps_.vendor)},
            {"aiDepth", caps_.aiDepth},      {"nvidia", caps_.nvidia},
            {"aiDepthSlow", caps_.aiDepthSlow}, {"aiDepthExperimental", caps_.aiDepthExperimental},
            {"aiDepthMs", caps_.aiDepthMs},  {"aiDepthNote", qs(aiDepthNote(caps_))},
            {"aiDepthReason", qs(caps_.aiDepthReason)}, {"nvidiaReason", qs(caps_.nvidiaReason)}};
}

bool Backend::settingAvailable(const QString& s) const { return refrakt::panel::settingAvailable(ss(s), caps_); }

QString Backend::unavailableText(const QString& s) const { return qs(settingUnavailableText(ss(s), caps_)); }

EffectGate Backend::gateFor(const QString& name) const {
    const EffectMeta* m = cat_.find(name);
    const bool needs = effectNeedsDepth(ss(name), m ? slist(m->needs) : std::vector<std::string>{});
    const bool optional = m && m->optionalNeeds.contains(QStringLiteral("depth"));
    return effectGate(ss(name), needs, optional, ss(panelMode()), caps_);
}

void Backend::setGpuOverride(const QString& vendor) {
    gpuOverride_ = vendor;
    refreshGpu();
}

void Backend::refreshGpu() {
    auto apply = [this](const GpuCaps& c) {
        caps_ = c;
        effectGroups_.clear();  // re-gate every effect
        rebuildEffectGroups();
        emit gpuChanged();
    };
    QString mock = gpuOverride_.isEmpty() ? qEnvironmentVariable("REFRAKT_GPU_VENDOR") : gpuOverride_;
    // a mocked `refraktd --providers` too: the CLI (same environment) evaluates both
    if (gpuOverride_.isEmpty() && qEnvironmentVariableIsSet("REFRAKT_PROVIDERS_JSON")) mock.clear();
    if (!mock.isEmpty()) {
        GpuCaps c = mockGpuCaps(ss(mock.trimmed().toLower()));
        const QString rt = qEnvironmentVariable("REFRAKT_DLSS5_RUNTIME");  // same mock as the CLI
        if (c.dlss5 && !rt.isNull()) c.dlss5 = !(rt.trimmed().isEmpty() || rt.trimmed() == QLatin1String("0"));
        apply(c);
        return;
    }
    runCli({QStringLiteral("gpu"), QStringLiteral("--json")}, [this, apply](int code, const QByteArray& out, const QByteArray&) {
        if (!gpuOverride_.isEmpty()) return;  // a mock set meanwhile (tests) wins
        const QJsonObject o = QJsonDocument::fromJson(out).object();
        GpuCaps c;  // unknown: everything offered
        if (code == 0 && o.contains(QStringLiteral("ai_depth"))) {
            c.known = true;
            c.vendor = ss(o.value(QStringLiteral("vendor")).toString());
            c.aiDepth = o.value(QStringLiteral("ai_depth")).toBool(true);
            c.nvidia = o.value(QStringLiteral("nvidia")).toBool(true);
            c.aiDepthReason = ss(o.value(QStringLiteral("ai_depth_reason")).toString());
            c.aiDepthSlow = o.value(QStringLiteral("ai_depth_slow")).toBool(false);
            c.aiDepthExperimental = o.value(QStringLiteral("ai_depth_experimental")).toBool(false);
            c.aiDepthMs = o.value(QStringLiteral("ai_depth_ms")).toDouble(0);
            c.nvidiaReason = ss(o.value(QStringLiteral("nvidia_reason")).toString());
            c.dlss5 = o.value(QStringLiteral("dlss5")).toBool(true);
            c.dlss5Reason = ss(o.value(QStringLiteral("dlss5_reason")).toString());
        }
        apply(c);
    }, 15000);
}

// ---- per-game hints ----------------------------------------------------------------

void Backend::updateHints() {
    const QString id = !sessionGameId_.isEmpty() ? sessionGameId_ : focusGameId_;
    const QVariantMap g = game(id);
    QVariantMap h = g.value(QStringLiteral("hints")).toMap();
    QVariantMap out;
    if (!h.isEmpty() && !h.value(QStringLiteral("effects")).toMap().isEmpty())
        out = QVariantMap{{"id", id},
                          {"name", g.value(QStringLiteral("name"))},
                          {"live", id == sessionGameId_},
                          {"engine", h.value(QStringLiteral("engine_name"))},
                          {"fromEngine", h.value(QStringLiteral("matched")).toString() == QLatin1String("engine")},
                          {"unverified", h.value(QStringLiteral("unverified"))},
                          {"effects", h.value(QStringLiteral("effects"))}};
    if (out == gameHints_) return;
    gameHints_ = out;
    emit hintsChanged();
}

void Backend::setFocusGame(const QString& id) {
    focusGameId_ = id;
    updateHints();
}

int Backend::applyGameHints() {
    const QVariantMap effs = gameHints_.value(QStringLiteral("effects")).toMap();
    QStringList off;
    for (const auto& r : chain_->rows()) {
        const QString rec = effs.value(r.name).toMap().value(QStringLiteral("rec")).toString();
        if (r.enabled && (rec == QLatin1String("off") || rec == QLatin1String("off_unless"))) off << r.name;
    }
    if (off.isEmpty()) {
        emit toast(QStringLiteral("This look already fits %1").arg(gameHints_.value("name").toString()), false);
        return 0;
    }
    for (const auto& n : off) chain_->setEnabledAt(chain_->indexOf(n), false);
    writeChainFromRows();
    QStringList titles;
    for (const auto& n : off) titles << qs(effectInfo(ss(n)).title);
    emit toast(QStringLiteral("Switched off for %1: %2").arg(gameHints_.value("name").toString(),
                                                            titles.join(QStringLiteral(", "))), false);
    return static_cast<int>(off.size());
}

void Backend::refreshWarnings() {
    QStringList enabled;
    for (const auto& r : chain_->rows())
        if (r.enabled) enabled << r.name;
    QStringList w = lookWarnings(enabled);
    for (const auto& e : cat_.errors) w << e;
    if (cat_.sources.isEmpty()) w << QStringLiteral("Effect list (effects.json) not found: run `refrakt install`.");
    chainWarnings_ = w;
}

// ---- misc ------------------------------------------------------------------------------

void Backend::copyText(const QString& t) {
    if (auto* cb = QGuiApplication::clipboard()) cb->setText(t);
    emit toast(QStringLiteral("Copied to the clipboard"), false);
}

void Backend::openUrl(const QString& url) { QDesktopServices::openUrl(QUrl(url)); }

void Backend::close() {
    flush();
    emit closeRequested();
}

QString Backend::summary() const {
    QStringList out;
    out << QStringLiteral("config: ") + cfgPath_;
    out << QStringLiteral("effects.json: ") +
               (cat_.sources.isEmpty() ? QStringLiteral("(none)") : cat_.sources.join(QStringLiteral(", ")));
    out << QStringLiteral("effects known: %1").arg(cat_.list.size());
    out << QStringLiteral("core ordering: ") + (haveCoreOrdering() ? QStringLiteral("yes") : QStringLiteral("no (CLI)"));
    QStringList rows, chain;
    for (const auto& r : chain_->rows()) {
        rows << r.name;
        if (r.enabled) chain << r.name;
    }
    out << QStringLiteral("rows: ") + rows.join(QStringLiteral(", "));
    out << QStringLiteral("chain: ") + chain.join(QStringLiteral(", "));
    QStringList pn;
    for (const auto& p : presets_) pn << p.toMap().value("name").toString() + QStringLiteral(" ") + p.toMap().value("cost").toString();
    out << QStringLiteral("presets: ") + pn.join(QStringLiteral(", "));
    out << QStringLiteral("current preset: ") + currentPreset() + (presetModified() ? QStringLiteral(" (modified)") : QString());
    out << QStringLiteral("warnings: ") + warnings_.join(QStringLiteral("; "));
    out << QStringLiteral("live: ") +
               (live_ ? QStringLiteral("%1 fps, %2 ms, GPU %3 ms, %4, game %5")
                            .arg(fps(), 0, 'f', 1).arg(frameMs(), 0, 'f', 2).arg(gpuMs(), 0, 'f', 2)
                            .arg(modeTitle(), gameName_)
                      : QStringLiteral("no game running"));
    out << QStringLiteral("mode: ") + (panelMode().isEmpty() ? QStringLiteral("(idle: all settings)") : panelMode());
    out << QStringLiteral("depth: %1 (%2)").arg(depthSource_, depthDetail_);
    out << QStringLiteral("motion: %1 (%2)").arg(motionSource_, motionDetail_);
    QStringList shown;
    for (const char* k : {"ai_depth", "estimated_motion", "depth_model", "frame_lead", "upscale", "engine_depth", "engine_motion"})
        if (settingVisible(QLatin1String(k))) shown << QLatin1String(k);
    out << QStringLiteral("mode settings shown: ") + shown.join(QStringLiteral(", "));
    out << QStringLiteral("gpu: %1%2, AI depth %3, NVIDIA features %4")
               .arg(caps_.vendor.empty() ? QStringLiteral("?") : qs(caps_.vendor), caps_.known ? QString() : QStringLiteral(" (unknown)"),
                    caps_.aiDepth ? QStringLiteral("yes") : QStringLiteral("no"), caps_.nvidia ? QStringLiteral("yes") : QStringLiteral("no"));
    QStringList blocked, nodepth;
    for (const auto& m : cat_.list) {
        const EffectGate g = gateFor(m.name);
        if (g.blocked) blocked << m.name;
        else if (!g.badge.empty()) nodepth << m.name + QStringLiteral(" (") + qs(g.badge) + QLatin1Char(')');
    }
    out << QStringLiteral("effects greyed out: ") + blocked.join(QStringLiteral(", "));
    out << QStringLiteral("effects marked: ") + nodepth.join(QStringLiteral(", "));
    QStringList na;
    for (const char* k : {"ai_depth", "ai_fallback", "depth_model", "nv_sleep", "smooth_motion", "dlss5", "nvidia_files", "framewarp"})
        if (!settingAvailable(QLatin1String(k))) na << QLatin1String(k);
    out << QStringLiteral("settings greyed out: ") + na.join(QStringLiteral(", "));
    out << QStringLiteral("latency: ") + latencyLabel() +
               QStringLiteral(", frame lead %1 us, smooth motion %2").arg(leadUs()).arg(smoothMotion() ? "on" : "off");
    out << QStringLiteral("games: %1%2").arg(games_.size()).arg(gamesError_.isEmpty() ? QString() : QStringLiteral(" (error: ") + gamesError_ + QLatin1Char(')'));
    return out.join(QLatin1Char('\n'));
}

}  // namespace refrakt::panel
