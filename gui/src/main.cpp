// SPDX-License-Identifier: MIT-0
// refrakt-panel v2 (Qt Quick). Home key: launching it again while it is open
// closes it (toggle), so the KDE global shortcut can simply run `refrakt-panel`.
// `--window` opens it as a normal resizable app window (launcher).
#include "backend.h"

#include <QApplication>
#include <QCommandLineParser>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QGuiApplication>
#include <QLocalServer>
#include <QLocalSocket>
#include <QPalette>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickImageProvider>
#include <QQuickItem>
#include <QQuickStyle>
#include <QIcon>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QQuickWindow>
#include <QScreen>
#include <QSettings>
#include <QStyleHints>
#include <QTextStream>
#include <QThread>
#include <QTimer>

#include <algorithm>
#include <cstdio>
#include <unistd.h>

#ifdef REFRAKT_PANEL_HAVE_LAYERSHELL
#include <LayerShellQt/Window>
#endif

using refrakt::panel::Backend;

// image://icon/<name>: theme icons (desktop entries, flatpak apps).
class IconProvider : public QQuickImageProvider {
public:
    IconProvider() : QQuickImageProvider(QQuickImageProvider::Pixmap) {}
    QPixmap requestPixmap(const QString& id, QSize* size, const QSize& requested) override {
        const int px = requested.width() > 0 ? requested.width() : 128;
        QPixmap p = QIcon::fromTheme(id).pixmap(px, px);
        if (size) *size = p.size();
        return p;
    }
};

static QString serverName() { return QStringLiteral("refrakt-panel-%1").arg(::getuid()); }

static bool toggleExisting() {
    QLocalSocket s;
    s.connectToServer(serverName());
    if (!s.waitForConnected(300)) return false;
    s.write("toggle\n");
    s.flush();
    s.waitForBytesWritten(300);
    s.disconnectFromServer();
    return true;
}

// Sizes (user 2026-12-14: settings were cut off in the old 480x800 overlay).
// Overlay: most of the screen height, ~40 % of its width (560..960 px);
// window: ~55 % x 90 %. Both remembered in ~/.config/refrakt/refrakt-panel.conf
// (never in refrakt.ini) and clamped to the current screen.
static const QSize kMinSize(480, 560);

static QRect screenArea() {
    if (QScreen* s = QGuiApplication::primaryScreen()) return s->availableGeometry();
    return QRect(0, 0, 1920, 1080);
}

static QSettings& panelSettings() {
    static QSettings s(QStringLiteral("refrakt"), QStringLiteral("refrakt-panel"));
    return s;
}

static QSize defaultSize(bool asWindow) {
    const QRect a = screenArea();
    if (asWindow)
        return QSize(std::clamp(int(a.width() * 0.55), 760, std::max(760, a.width())),
                     std::max(kMinSize.height(), int(a.height() * 0.9)));
    return QSize(std::clamp(int(a.width() * 0.4), 560, 960), std::max(kMinSize.height(), a.height() - 48));
}

static QSize rememberedSize(bool asWindow) {
    const QRect a = screenArea();
    QSize sz = panelSettings().value(asWindow ? QStringLiteral("window/size") : QStringLiteral("overlay/size"),
                                     defaultSize(asWindow)).toSize();
    if (!sz.isValid()) sz = defaultSize(asWindow);
    const int maxH = asWindow ? a.height() : a.height() - 48;
    return QSize(std::clamp(sz.width(), kMinSize.width(), std::max(kMinSize.width(), a.width() - 48)),
                 std::clamp(sz.height(), kMinSize.height(), std::max(kMinSize.height(), maxH)));
}

static void rememberSize(bool asWindow, const QSize& sz) {
    if (!sz.isValid()) return;
    panelSettings().setValue(asWindow ? QStringLiteral("window/size") : QStringLiteral("overlay/size"), sz);
    panelSettings().sync();
}

static void placeOverlay(QQuickWindow* w, bool useLayerShell, QSize overlaySize) {
    w->resize(overlaySize);
#ifdef REFRAKT_PANEL_HAVE_LAYERSHELL
    if (useLayerShell && QGuiApplication::platformName().startsWith(QLatin1String("wayland"))) {
        if (auto* lw = LayerShellQt::Window::get(w)) {
            lw->setLayer(LayerShellQt::Window::LayerOverlay);
            lw->setAnchors(LayerShellQt::Window::Anchors(LayerShellQt::Window::AnchorTop |
                                                         LayerShellQt::Window::AnchorRight));
            lw->setMargins(QMargins(0, 24, 24, 0));
            lw->setExclusiveZone(-1);
            lw->setKeyboardInteractivity(LayerShellQt::Window::KeyboardInteractivityOnDemand);
            lw->setScope(QStringLiteral("refrakt-panel"));
            lw->setWantsToBeOnActiveScreen(true);
            lw->setDesiredSize(overlaySize);
            // the left-edge grip in Main.qml resizes the overlay (anchored right)
            QObject::connect(w, &QWindow::widthChanged, w, [w, lw] { lw->setDesiredSize(w->size()); });
            QObject::connect(w, &QWindow::heightChanged, w, [w, lw] { lw->setDesiredSize(w->size()); });
            return;
        }
    }
#else
    (void)useLayerShell;
#endif
    w->setFlags(Qt::FramelessWindowHint | Qt::WindowStaysOnTopHint | Qt::Tool);
    if (QScreen* s = QGuiApplication::primaryScreen()) {
        QRect g = s->availableGeometry();
        w->setPosition(g.right() - overlaySize.width() - 24, g.top() + 24);
        // keep the right edge in place when the grip changes the width
        QObject::connect(w, &QWindow::widthChanged, w, [w, g] { w->setX(g.right() - w->width() - 24); });
    }
}

static QPalette themedPalette(bool dark) {
    QPalette p;
    auto set = [&p](QPalette::ColorRole r, const QColor& c) {
        p.setColor(QPalette::All, r, c);
        p.setColor(QPalette::Disabled, r, c);
    };
    if (dark) {  // Breeze Dark
        set(QPalette::Window, QColor(0x20, 0x23, 0x26));
        set(QPalette::WindowText, QColor(0xfc, 0xfc, 0xfc));
        set(QPalette::Base, QColor(0x14, 0x16, 0x18));
        set(QPalette::AlternateBase, QColor(0x1d, 0x1f, 0x22));
        set(QPalette::Text, QColor(0xfc, 0xfc, 0xfc));
        set(QPalette::Button, QColor(0x29, 0x2c, 0x30));
        set(QPalette::ButtonText, QColor(0xfc, 0xfc, 0xfc));
        set(QPalette::Highlight, QColor(0x3d, 0xae, 0xe9));
        set(QPalette::HighlightedText, QColor(0xfc, 0xfc, 0xfc));
        set(QPalette::PlaceholderText, QColor(0xa1, 0xa9, 0xb1));
        set(QPalette::Mid, QColor(0x40, 0x44, 0x48));
        set(QPalette::Light, QColor(0x40, 0x44, 0x48));
        set(QPalette::Dark, QColor(0x10, 0x11, 0x12));
        set(QPalette::ToolTipBase, QColor(0x29, 0x2c, 0x30));
        set(QPalette::ToolTipText, QColor(0xfc, 0xfc, 0xfc));
        p.setColor(QPalette::Disabled, QPalette::Text, QColor(0x70, 0x74, 0x78));
        p.setColor(QPalette::Disabled, QPalette::WindowText, QColor(0x70, 0x74, 0x78));
        p.setColor(QPalette::Disabled, QPalette::ButtonText, QColor(0x70, 0x74, 0x78));
    } else {  // Breeze
        set(QPalette::Window, QColor(0xef, 0xf0, 0xf1));
        set(QPalette::WindowText, QColor(0x23, 0x26, 0x29));
        set(QPalette::Base, QColor(0xff, 0xff, 0xff));
        set(QPalette::AlternateBase, QColor(0xf7, 0xf7, 0xf7));
        set(QPalette::Text, QColor(0x23, 0x26, 0x29));
        set(QPalette::Button, QColor(0xfc, 0xfc, 0xfc));
        set(QPalette::ButtonText, QColor(0x23, 0x26, 0x29));
        set(QPalette::Highlight, QColor(0x3d, 0xae, 0xe9));
        set(QPalette::HighlightedText, QColor(0xff, 0xff, 0xff));
        set(QPalette::PlaceholderText, QColor(0x70, 0x7d, 0x8a));
        set(QPalette::Mid, QColor(0xc4, 0xc9, 0xcd));
        set(QPalette::Light, QColor(0xff, 0xff, 0xff));
        set(QPalette::Dark, QColor(0x88, 0x8e, 0x93));
        set(QPalette::ToolTipBase, QColor(0xf7, 0xf7, 0xf7));
        set(QPalette::ToolTipText, QColor(0x23, 0x26, 0x29));
        p.setColor(QPalette::Disabled, QPalette::Text, QColor(0xa0, 0xa4, 0xa8));
        p.setColor(QPalette::Disabled, QPalette::WindowText, QColor(0xa0, 0xa4, 0xa8));
        p.setColor(QPalette::Disabled, QPalette::ButtonText, QColor(0xa0, 0xa4, 0xa8));
    }
    return p;
}

static bool haveQmlModule(const QString& rel) {
    for (const QString& d : {QStringLiteral("/usr/lib/qt6/qml"), QStringLiteral("/usr/lib64/qt6/qml"),
                             QStringLiteral("/usr/lib/x86_64-linux-gnu/qt6/qml")})
        if (QFileInfo::exists(d + QLatin1Char('/') + rel + QStringLiteral("/qmldir"))) return true;
    return false;
}

// --selftest fails on QML errors/warnings from our own files.
static int g_qmlProblems = 0;
static QtMessageHandler g_prevHandler = nullptr;
static void selftestHandler(QtMsgType t, const QMessageLogContext& ctx, const QString& msg) {
    // missing game art/icons are expected (the initial letter is shown instead)
    const bool missingImage = msg.contains(QLatin1String("Failed to get image")) || msg.contains(QLatin1String("Cannot open"));
    if (t != QtDebugMsg && t != QtInfoMsg && msg.contains(QLatin1String("qrc:/refrakt/")) && !missingImage) ++g_qmlProblems;
    (void)g_prevHandler;  // stderr, not the journal: test logs must show it
    std::fprintf(stderr, "%s\n", qPrintable(qFormatLogMessage(t, ctx, msg)));
}

static void spin(int ms) {
    QElapsedTimer t;
    t.start();
    while (t.elapsed() < ms) {
        QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
        QThread::msleep(5);
    }
}

// ---- --check-text: no elided / clipped text -----------------------------------------
// A visible Text is a problem when it is elided (truncated), wider than its box
// without wrapping, or sticks out past the right edge of the window or of a
// clipping parent (cut off). Items scrolled out of view vertically are fine.
static bool effectivelyVisible(QQuickItem* it) {
    for (QQuickItem* p = it; p; p = p->parentItem())
        if (!p->isVisible() || p->opacity() <= 0.01) return false;
    return true;
}

// visual tree (Repeater / ScrollView children are not QObject children)
static void collectItems(QQuickItem* it, QList<QQuickItem*>* out) {
    for (QQuickItem* c : it->childItems()) {
        out->append(c);
        collectItems(c, out);
    }
}

// allowPathElide: file paths shown with ElideMiddle (Settings > Files) are elided on purpose.
static int checkTexts(QQuickWindow* win, QQuickItem* root, const QString& where, bool allowPathElide = false) {
    int bad = 0;
    const qreal winW = win->width();
    QList<QQuickItem*> all;
    collectItems(root, &all);
    for (QQuickItem* it : all) {
        if (!it->inherits("QQuickText") || !effectivelyVisible(it)) continue;
        const QString text = it->property("text").toString();
        if (text.trimmed().isEmpty() || it->width() <= 0) continue;
        QString why;
        if (allowPathElide && it->property("elide").toInt() == 2 /* Text.ElideMiddle */) continue;
        if (it->property("truncated").toBool()) why = QStringLiteral("elided/truncated");
        const int wrap = it->property("wrapMode").toInt();
        if (why.isEmpty() && wrap == 0 && it->implicitWidth() > it->width() + 1.5) why = QStringLiteral("wider than its box");
        const QRectF r = it->mapRectToScene(QRectF(0, 0, std::min(it->width(), it->implicitWidth()), it->height()));
        if (why.isEmpty() && r.right() > winW + 0.5) why = QStringLiteral("cut off at the window edge");
        if (why.isEmpty())
            for (QQuickItem* p = it->parentItem(); p; p = p->parentItem())
                if (p->clip()) {
                    const QRectF c = p->mapRectToScene(QRectF(0, 0, p->width(), p->height()));
                    if (r.right() > c.right() + 0.5 || r.left() < c.left() - 0.5) why = QStringLiteral("clipped by its parent");
                    break;
                }
        if (!why.isEmpty()) {
            ++bad;
            QTextStream(stderr) << "text check [" << where << "]: \"" << text.left(80) << "\" " << why << " (w "
                                << it->width() << ", needs " << it->implicitWidth() << ")\n";
        }
    }
    return bad;
}

static int checkAllEffectTexts(QQuickWindow* win) {
    QQuickItem* look = win->findChild<QQuickItem*>(QStringLiteral("lookPage"));
    if (!look) {
        QTextStream(stderr) << "text check: lookPage not found\n";
        return 1;
    }
    QMetaObject::invokeMethod(win, "goTo", Q_ARG(QVariant, QStringLiteral("look")));
    QVariant names;
    QMetaObject::invokeMethod(look, "allEffectNames", Q_RETURN_ARG(QVariant, names));
    int bad = 0;
    // the effect list itself (every group open)
    QMetaObject::invokeMethod(look, "openAllGroups");
    spin(150);
    bad += checkTexts(win, look, QStringLiteral("effect list"));
    for (const QString& n : names.toStringList()) {
        QMetaObject::invokeMethod(look, "showSettings", Q_ARG(QVariant, n), Q_ARG(QVariant, true));
        spin(120);
        QQuickItem* pane = win->findChild<QQuickItem*>(QStringLiteral("settingsPane"));
        if (!pane) return bad + 1;
        bad += checkTexts(win, pane, n);
        // every setting of a built-in effect must explain itself
        QList<QQuickItem*> items;
        collectItems(pane, &items);
        for (QQuickItem* it : items) {
            if (!it->objectName().startsWith(QLatin1String("param_")) || n.startsWith(QLatin1String("fx:"))) continue;
            const QVariantMap p = it->property("p").toMap();
            if (p.value(QStringLiteral("desc")).toString().trimmed().isEmpty()) {
                ++bad;
                QTextStream(stderr) << "text check [" << n << "]: setting " << p.value(QStringLiteral("key")).toString()
                                    << " has no description\n";
            }
        }
    }
    QTextStream(stdout) << "text check: " << names.toStringList().size() << " effects\n";
    return bad;
}

// ---- --drag NAME:INDEX: a real mouse drag of an Enabled row (offscreen) ------------
// Presses the row's handle, moves in small steps (frames for a GIF), drops, then
// checks: NAME is the INDEX-th enabled effect, exactly one refrakt.ini write, and
// (INDEX > 0) Alt+Up on the row moves it back one place.
static QQuickItem* findShown(QQuickWindow* win, const QString& name) {
    QList<QQuickItem*> all;
    collectItems(win->contentItem(), &all);
    for (QQuickItem* c : all)
        if (c->objectName() == name && effectivelyVisible(c)) return c;
    return nullptr;
}

static QStringList enabledNames(const Backend& b) {
    QStringList out;
    for (const QVariant& v : b.enabledEffects()) out << v.toMap().value(QStringLiteral("name")).toString();
    return out;
}

static void sendMouse(QQuickWindow* win, QEvent::Type t, const QPointF& p, Qt::MouseButtons buttons) {
    const Qt::MouseButton button = t == QEvent::MouseMove ? Qt::NoButton : Qt::LeftButton;  // else a move reads as a press
    QMouseEvent ev(t, p, p, win->mapToGlobal(p), button, buttons, Qt::NoModifier);
    QCoreApplication::sendEvent(win, &ev);
}

static int simulateDrag(QQuickWindow* win, const Backend& backend, const QString& spec, const QString& framesBase) {
    const int colon = static_cast<int>(spec.lastIndexOf(QLatin1Char(':')));
    const QString name = spec.left(colon);
    const int to = spec.mid(colon + 1).toInt();
    const QStringList before = enabledNames(backend);
    const int from = static_cast<int>(before.indexOf(name));
    QQuickItem* handle = findShown(win, QStringLiteral("dragHandle_") + name);
    QQuickItem* row = findShown(win, QStringLiteral("orderRow_") + name);
    QQuickItem* target = findShown(win, QStringLiteral("orderRow_") + before.value(to));
    QTextStream out(stdout);
    if (from < 0 || !handle || !row || !target || to < 0 || to >= before.size()) {
        QTextStream(stderr) << "drag: " << spec << " not found in the Enabled list (" << before.join(QLatin1Char(',')) << ")\n";
        return 5;
    }
    int frame = 0;
    auto grab = [&] {
        if (framesBase.isEmpty()) return;
        win->grabWindow().save(QStringLiteral("%1-drag-%2.png").arg(framesBase).arg(frame++, 2, 10, QLatin1Char('0')));
    };
    const int writes0 = backend.configWrites();
    const QPointF a = handle->mapToScene(QPointF(handle->width() / 2, handle->height() / 2));
    const qreal rowMid = row->mapToScene(QPointF(0, row->height() / 2)).y();
    const qreal tgtMid = target->mapToScene(QPointF(0, target->height() / 2)).y();
    const QPointF b(a.x() + 6, a.y() + (tgtMid - rowMid) + (to > from ? 0.15 : -0.15) * target->height());
    grab();
    sendMouse(win, QEvent::MouseButtonPress, a, Qt::LeftButton);
    spin(60);
    grab();
    const int steps = 24;
    for (int i = 1; i <= steps; ++i) {
        const qreal t = static_cast<qreal>(i) / steps;
        const qreal e = t * t * (3 - 2 * t);  // ease in/out, like a hand
        sendMouse(win, QEvent::MouseMove, a + (b - a) * e, Qt::LeftButton);
        spin(30);
        if (i % 2 == 0) grab();
    }
    spin(250);  // the others finish sliding
    grab();
    sendMouse(win, QEvent::MouseButtonRelease, b, Qt::NoButton);
    spin(80);
    grab();
    spin(500);  // drop animation + the debounced config write
    grab();
    const QStringList after = enabledNames(backend);
    const int writes = backend.configWrites() - writes0;
    out << "drag: " << before.join(QLatin1Char(',')) << " -> " << after.join(QLatin1Char(',')) << ", " << writes
        << " config write(s), order " << (backend.manualOrder() ? "manual" : "auto") << '\n';
    if (after.indexOf(name) != to || writes != (from == to ? 0 : 1)) {
        QTextStream(stderr) << "drag: expected " << name << " at " << to << " with one config write\n";
        return 5;
    }
    if (to > 0) {  // keyboard: Alt+Up on the dragged row moves it back one place
        if (QQuickItem* h = findShown(win, QStringLiteral("dragHandle_") + name)) h->forceActiveFocus();
        QKeyEvent press(QEvent::KeyPress, Qt::Key_Up, Qt::AltModifier);
        QKeyEvent release(QEvent::KeyRelease, Qt::Key_Up, Qt::AltModifier);
        QCoreApplication::sendEvent(win, &press);
        QCoreApplication::sendEvent(win, &release);
        spin(500);
        grab();
        const QStringList k = enabledNames(backend);
        out << "alt+up: " << k.join(QLatin1Char(',')) << '\n';
        if (k.indexOf(name) != to - 1) {
            QTextStream(stderr) << "drag: Alt+Up did not move " << name << " up\n";
            return 5;
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    // Software scene graph by default: the panel sits next to a running game and
    // must not create a GPU context (or pull Vulkan layers into itself).
    bool gpu = false;
    for (int i = 1; i < argc; ++i)
        if (QByteArray(argv[i]) == "--gpu") gpu = true;
    if (!gpu && qEnvironmentVariableIsEmpty("QT_QUICK_BACKEND"))
        QQuickWindow::setGraphicsApi(QSGRendererInterface::Software);

    QApplication app(argc, argv);
    QApplication::setApplicationName(QStringLiteral("refrakt-panel"));
    QApplication::setApplicationDisplayName(QStringLiteral("refrakt"));
    QApplication::setDesktopFileName(QStringLiteral("refrakt-panel"));
    QApplication::setQuitOnLastWindowClosed(true);

    QCommandLineParser cli;
    cli.setApplicationDescription(QStringLiteral("refrakt: pick a game, choose a look, play"));
    cli.addHelpOption();
    QCommandLineOption selftest(QStringLiteral("selftest"),
                                QStringLiteral("Build the UI without showing it, print a summary and exit "
                                               "(use with QT_QPA_PLATFORM=offscreen)."));
    QCommandLineOption shot(QStringLiteral("screenshot"), QStringLiteral("With --selftest: save the window as an image."),
                            QStringLiteral("file"));
    QCommandLineOption page(QStringLiteral("page"),
                            QStringLiteral("Start page: play, game, add (ReShade list), look, effects, save (save dialog), settings."), QStringLiteral("page"));
    QCommandLineOption gameOpt(QStringLiteral("game"), QStringLiteral("With --page game: the game id to open."),
                               QStringLiteral("id"));
    QCommandLineOption theme(QStringLiteral("theme"), QStringLiteral("Force dark or light colours."),
                             QStringLiteral("dark|light"));
    QCommandLineOption gamesJson(QStringLiteral("games-json"),
                                 QStringLiteral("Read the game list from this file instead of `refrakt games list` (tests)."),
                                 QStringLiteral("file"));
    QCommandLineOption window(QStringLiteral("window"), QStringLiteral("Open as a normal window (launcher) instead of the overlay."));
    QCommandLineOption size(QStringLiteral("size"), QStringLiteral("Window size WxH (screenshots)."), QStringLiteral("WxH"));
    QCommandLineOption noLayer(QStringLiteral("no-layer-shell"),
                               QStringLiteral("Use a frameless always-on-top window instead of a layer-shell overlay."));
    QCommandLineOption noToggle(QStringLiteral("no-toggle"), QStringLiteral("Do not close an already open panel; open another one."));
    QCommandLineOption gpuOpt(QStringLiteral("gpu"), QStringLiteral("Render with the GPU (OpenGL) instead of the CPU."));
    QCommandLineOption style(QStringLiteral("qstyle"), QStringLiteral("Qt Quick Controls style (default: org.kde.desktop if installed, else Fusion)."),
                             QStringLiteral("name"));
    QCommandLineOption expectShown(QStringLiteral("expect-shown"),
                                   QStringLiteral("With --selftest: fail unless these objectNames are visible (comma list)."),
                                   QStringLiteral("names"));
    QCommandLineOption expectHidden(QStringLiteral("expect-hidden"),
                                    QStringLiteral("With --selftest: fail if these objectNames are visible (comma list)."),
                                    QStringLiteral("names"));
    QCommandLineOption statsJson(QStringLiteral("stats-json"),
                                 QStringLiteral("Read live stats from this file, always as live (tests)."), QStringLiteral("file"));
    QCommandLineOption effectOpt(QStringLiteral("effect"),
                                 QStringLiteral("With --selftest --page look: open the settings of this effect."),
                                 QStringLiteral("name"));
    QCommandLineOption openAll(QStringLiteral("open-all"),
                               QStringLiteral("With --effect: expand every settings section (Advanced too)."));
    QCommandLineOption checkText(QStringLiteral("check-text"),
                                 QStringLiteral("With --selftest: open every effect's settings (all sections) and fail "
                                                "(exit 4) if any visible text is elided, clipped or cut off."));
    QCommandLineOption modeOpt(QStringLiteral("mode"),
                               QStringLiteral("Show the settings of this mode while no game runs (tests)."),
                               QStringLiteral("inject|overlay"));
    QCommandLineOption gpuVendor(QStringLiteral("gpu-vendor"),
                                 QStringLiteral("Pretend this GPU instead of asking `refrakt gpu` (tests, screenshots; "
                                                "same as REFRAKT_GPU_VENDOR)."),
                                 QStringLiteral("nvidia|amd|intel|none"));
    QCommandLineOption expectDisabled(QStringLiteral("expect-disabled"),
                                      QStringLiteral("With --selftest: fail unless these objectNames are visible and disabled (comma list)."),
                                      QStringLiteral("names"));
    QCommandLineOption dragOpt(QStringLiteral("drag"),
                               QStringLiteral("With --selftest --page look: drag this Enabled effect to place INDEX with the "
                                              "mouse, then Alt+Up (exit 5 if the order or the single config write is wrong; "
                                              "frames next to --screenshot)."),
                               QStringLiteral("NAME:INDEX"));
    QCommandLineOption configFrom(QStringLiteral("config-from"),
                                  QStringLiteral("With --selftest: start from a copy of this refrakt.ini ($REFRAKT_CONFIG is "
                                                 "overwritten; tests that change the config)."),
                                  QStringLiteral("file"));
    for (auto* o : {&selftest, &shot, &page, &gameOpt, &theme, &gamesJson, &window, &size, &noLayer, &noToggle, &gpuOpt, &style,
                    &statsJson, &modeOpt, &expectShown, &expectHidden, &effectOpt, &openAll, &checkText, &gpuVendor,
                    &expectDisabled, &dragOpt, &configFrom})
        cli.addOption(*o);
    cli.process(app);

    const bool test = cli.isSet(selftest);
    if (test) g_prevHandler = qInstallMessageHandler(selftestHandler);
    if (!test && !cli.isSet(noToggle) && toggleExisting()) return 0;

    // Look native on KDE (Breeze via qqc2-desktop-style), Fusion elsewhere.
    if (cli.isSet(style)) QQuickStyle::setStyle(cli.value(style));
    else if (qEnvironmentVariableIsEmpty("QT_QUICK_CONTROLS_STYLE"))
        // The KDE style takes its colours from the KDE colour scheme, so only use
        // it on a KDE session (elsewhere they could disagree with the palette).
        QQuickStyle::setStyle(haveQmlModule(QStringLiteral("org/kde/desktop")) &&
                                      (qEnvironmentVariable("XDG_CURRENT_DESKTOP").contains(QLatin1String("KDE")) ||
                                       qEnvironmentVariable("QT_QPA_PLATFORMTHEME") == QLatin1String("kde"))
                                  ? QStringLiteral("org.kde.desktop")
                                  : QStringLiteral("Fusion"));
    if (cli.isSet(theme)) {
        QGuiApplication::setPalette(themedPalette(cli.value(theme) == QLatin1String("dark")));
    } else if (QGuiApplication::platformName() == QLatin1String("offscreen")) {
        // offscreen has no platform theme: follow the desktop's scheme hint
        QGuiApplication::setPalette(themedPalette(QGuiApplication::styleHints()->colorScheme() == Qt::ColorScheme::Dark));
    }

    if (test && cli.isSet(configFrom)) {
        const QString dst = qEnvironmentVariable("REFRAKT_CONFIG");
        QDir().mkpath(QFileInfo(dst).absolutePath());
        QFile::remove(dst);
        if (dst.isEmpty() || !QFile::copy(cli.value(configFrom), dst) ||
            !QFile::setPermissions(dst, QFileDevice::ReadOwner | QFileDevice::WriteOwner)) {
            QTextStream(stderr) << "refrakt-panel: --config-from needs $REFRAKT_CONFIG (could not copy)\n";
            return 1;
        }
    }
    Backend backend;
    if (cli.isSet(gamesJson)) backend.setGamesJsonFile(cli.value(gamesJson));
    if (cli.isSet(statsJson)) backend.setStatsFile(cli.value(statsJson));
    if (cli.isSet(modeOpt)) backend.setModeOverride(cli.value(modeOpt));
    if (cli.isSet(gpuVendor)) backend.setGpuOverride(cli.value(gpuVendor));

    if (QIcon::themeName().isEmpty() || QIcon::themeName() == QLatin1String("hicolor"))
        QIcon::setThemeName(QGuiApplication::palette().color(QPalette::Window).lightness() < 128 ? QStringLiteral("breeze-dark")
                                                                                                 : QStringLiteral("breeze"));

    QQmlApplicationEngine engine;
    engine.addImageProvider(QStringLiteral("icon"), new IconProvider);
    engine.rootContext()->setContextProperty(QStringLiteral("rk"), &backend);
    const bool asWindow = cli.isSet(window);
    QSize sz = test ? (asWindow ? QSize(1040, 900) : QSize(560, 1000)) : rememberedSize(asWindow);
    if (cli.isSet(size)) {
        QStringList p = cli.value(size).split(QLatin1Char('x'));
        if (p.size() == 2) sz = QSize(p[0].toInt(), p[1].toInt());
    }
    engine.setInitialProperties({{QStringLiteral("overlay"), !asWindow},
                                 {QStringLiteral("startPage"), cli.value(page)},
                                 {QStringLiteral("startGame"), cli.value(gameOpt)},
                                 {QStringLiteral("startEffect"), cli.value(effectOpt)},
                                 {QStringLiteral("startOpenAll"), cli.isSet(openAll)},
                                 {QStringLiteral("width"), sz.width()},
                                 {QStringLiteral("height"), sz.height()}});
    engine.load(QUrl(QStringLiteral("qrc:/refrakt/qml/Main.qml")));
    if (engine.rootObjects().isEmpty()) {
        QTextStream(stderr) << "refrakt-panel: the user interface failed to load (Qt Quick Controls missing?)\n";
        return 1;
    }
    auto* win = qobject_cast<QQuickWindow*>(engine.rootObjects().first());
    if (!win) return 1;
    QObject::connect(&backend, &Backend::closeRequested, win, &QWindow::close);

    if (test) {
        if (cli.isSet(gamesJson) || cli.value(page) == QLatin1String("play") || cli.value(page) == QLatin1String("game") ||
            cli.value(page).isEmpty())
            backend.refreshGames();
        QElapsedTimer t;
        t.start();
        while (backend.gamesLoading() && t.elapsed() < 60000) spin(50);
        QMetaObject::invokeMethod(win, "selftestReady");
        int rc = 0;
        if (cli.isSet(shot)) {
            win->resize(sz);
            win->show();
            spin(1500);  // images load asynchronously
            QDir().mkpath(QFileInfo(cli.value(shot)).absolutePath());
            QImage img = win->grabWindow();
            if (img.isNull() || !img.save(cli.value(shot))) {
                QTextStream(stderr) << "refrakt-panel: could not save " << cli.value(shot) << '\n';
                rc = 1;
            }
        }
        QTextStream(stdout) << backend.summary() << '\n';
        // Mode audit: named items must be shown / hidden on the start page.
        auto checkVisible = [&](const QString& list, bool want) {
            for (const QString& n : list.split(QLatin1Char(','), Qt::SkipEmptyParts)) {
                QQuickItem* it = win->contentItem()->findChild<QQuickItem*>(n);
                if (!it && win->contentItem()->parentItem()) it = win->findChild<QQuickItem*>(n);
                if (!it) it = win->findChild<QQuickItem*>(n);
                if (!it) {  // Repeater delegates are only in the visual tree
                    QList<QQuickItem*> all;
                    collectItems(win->contentItem(), &all);
                    for (QQuickItem* c : all)
                        if (c->objectName() == n && (!it || (c->isVisible() && !it->isVisible()))) it = c;
                }
                const bool vis = it && it->isVisible();
                QTextStream(stdout) << "item " << n << ": " << (it ? (vis ? "shown" : "hidden") : "missing") << '\n';
                if (!it || vis != want) {
                    QTextStream(stderr) << "refrakt-panel: " << n << (it ? (want ? " is hidden" : " is shown") : " not found")
                                        << ", expected " << (want ? "shown" : "hidden") << '\n';
                    if (rc == 0) rc = 3;
                }
            }
        };
        if (cli.isSet(checkText)) {
            if (!cli.isSet(shot)) {
                win->resize(sz);
                win->show();
                spin(300);
            }
            // --page settings: the Settings page's own texts (latency, fps target, ...)
            int bad = 0;
            if (cli.value(page) == QLatin1String("settings")) {
                QQuickItem* sp = win->findChild<QQuickItem*>(QStringLiteral("settingsPage"));
                bad = sp ? checkTexts(win, sp, QStringLiteral("settings"), true) : 1;
                if (!sp) QTextStream(stderr) << "text check: settingsPage not found\n";
            } else {
                bad = checkAllEffectTexts(win);
            }
            QTextStream(stdout) << "text check: " << bad << " problem(s)\n";
            if (bad > 0 && rc == 0) rc = 4;
        }
        if (cli.isSet(dragOpt)) {
            if (!cli.isSet(shot)) {
                win->resize(sz);
                win->show();
                spin(300);
            }
            QString base = cli.value(shot);
            if (base.endsWith(QLatin1String(".png"))) base.chop(4);
            const int d = simulateDrag(win, backend, cli.value(dragOpt), base);
            if (d != 0 && rc == 0) rc = d;
        }
        checkVisible(cli.value(expectShown), true);
        checkVisible(cli.value(expectHidden), false);
        // GPU gate: greyed out, not hidden
        for (const QString& n : cli.value(expectDisabled).split(QLatin1Char(','), Qt::SkipEmptyParts)) {
            QQuickItem* it = win->findChild<QQuickItem*>(n);
            if (!it) {  // Repeater delegates are only in the visual tree
                QList<QQuickItem*> all;
                collectItems(win->contentItem(), &all);
                for (QQuickItem* c : all)
                    if (c->objectName() == n && (!it || (c->isVisible() && !it->isVisible()))) it = c;
            }
            const bool ok = it && it->isVisible() && !it->isEnabled();
            QTextStream(stdout) << "item " << n << ": "
                                << (it ? (it->isVisible() ? (it->isEnabled() ? "enabled" : "disabled") : "hidden") : "missing") << '\n';
            if (!ok) {
                QTextStream(stderr) << "refrakt-panel: " << n << " is not shown disabled\n";
                if (rc == 0) rc = 3;
            }
        }
        if (g_qmlProblems > 0) {
            QTextStream(stderr) << "refrakt-panel: " << g_qmlProblems << " QML warning(s)\n";
            if (rc == 0) rc = 2;
        }
        return rc;
    }

    QLocalServer server;
    QLocalServer::removeServer(serverName());
    server.setSocketOptions(QLocalServer::UserAccessOption);
    server.listen(serverName());
    QObject::connect(&server, &QLocalServer::newConnection, win, [&] {
        while (QLocalSocket* c = server.nextPendingConnection()) {
            QObject::connect(c, &QLocalSocket::readyRead, c, [c, &backend] {
                if (c->readAll().startsWith("toggle")) backend.close();
                c->deleteLater();
            });
        }
    });

    if (!cli.isSet(size)) {  // a size given on the command line is not remembered
        QObject::connect(&app, &QCoreApplication::aboutToQuit, win, [win, asWindow] { rememberSize(asWindow, win->size()); });
        QObject::connect(win, &QWindow::visibleChanged, win, [win, asWindow](bool v) {
            if (!v) rememberSize(asWindow, win->size());
        });
    }
    if (asWindow) {
        win->resize(sz);
        win->setTitle(QStringLiteral("refrakt"));
    } else {
        placeOverlay(win, !cli.isSet(noLayer), sz);
    }
    win->show();
    win->raise();
    win->requestActivate();
    backend.refreshGames();
    return app.exec();
}
