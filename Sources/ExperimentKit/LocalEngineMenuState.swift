import Foundation

// What the toolbar's connection menu says, as decisions rather than as view
// code. The menu is glue (`ClusterConnectionDot`); a control whose title is
// decided in the view cannot be held against the state it describes, and a
// field report found two that had drifted: "Connect" under a toolbar that
// said "Connected", and no Stop beside an engine that was running.

/// A status sentence, short enough for a menu.
///
/// A menu cuts a line that is too wide in the MIDDLE, so a long status read
/// as its first words, an ellipsis, and its last words, with the part that
/// mattered missing and no way to read it. A sentence shown in a menu
/// arrives short, and marked when there is more; the whole sentence is the
/// line's hover text and is shown in full in the engine sheet.
public enum MenuLine {
    /// Wide enough for the menu's own longest item, with room to spare.
    public static let limit = 60
    /// The sentences here join their clauses with a spaced dash.
    static let clauseBreak = " — "
    static let more = " …"

    /// `sentence` whole when it fits; otherwise its leading clauses for as
    /// long as they fit, or its leading words when the first clause alone
    /// does not, followed by an ellipsis.
    public static func short(_ sentence: String, limit: Int = MenuLine.limit) -> String {
        guard sentence.count > limit else { return sentence }
        let room = max(limit - more.count, 1)
        var kept = ""
        for clause in sentence.components(separatedBy: clauseBreak) {
            let next = kept.isEmpty ? clause : kept + clauseBreak + clause
            guard next.count <= room else { break }
            kept = next
        }
        if kept.isEmpty {
            // No clause fits: cut between words.
            let head = String(sentence.prefix(room + 1))
            kept = head.lastIndex(of: " ").map { String(head[..<$0]) }
                ?? String(sentence.prefix(room))
        }
        return kept + more
    }

    /// Whether the menu shows less than the whole sentence.
    public static func isShortened(_ sentence: String, limit: Int = MenuLine.limit) -> Bool {
        sentence.count > limit
    }
}

/// The one connect control in the connection menu.
public enum ConnectionMenuAction: Equatable, Sendable {
    /// Open the transport if the site needs one, and ask for capabilities.
    case connect
    /// The server already answered: ask again. A server reached by its
    /// address has no transport of ours to close, so there is no Disconnect
    /// to offer for it — and "Connect" beside "Connected" reads as broken.
    case reconnect
    /// Close the SSH tunnel.
    case disconnect

    /// The action to offer for the active site. An SSH site follows its
    /// tunnel, which is the thing Disconnect closes. Any other site follows
    /// the connection's own three facts (`ConnectionPhase`).
    public static func offered(
        isSSHTransport: Bool, tunnel: TunnelState,
        phase: ClusterConnectionStore.ConnectionPhase
    ) -> ConnectionMenuAction {
        if isSSHTransport {
            switch tunnel {
            case .up, .opening, .degraded: return .disconnect
            case .idle, .needsAuth, .closed: return .connect
            }
        }
        return phase == .connected ? .reconnect : .connect
    }

    public var title: String {
        switch self {
        case .connect: "Connect"
        case .reconnect: "Reconnect"
        case .disconnect: "Disconnect"
        }
    }

    public var help: String {
        switch self {
        case .connect:
            "opens the transport if this site needs one and asks the server "
                + "for its capabilities — the handshake every server-side "
                + "panel waits on"
        case .reconnect:
            "asks the server for its capabilities, models, and agents again "
                + "— the connection is already up, and nothing running on "
                + "the server is touched"
        case .disconnect:
            "closes the SSH tunnel to this site; queued and running cluster "
                + "jobs keep going, and Connect reopens it"
        }
    }
}

/// Whether the app switches to the Python engine on this Mac when the engine
/// comes up — started from the menu, found running when the app opened, or
/// picked up after the engine setup started it.
public enum LocalEngineAutoConnect: Equatable, Sendable {
    /// Make the engine's entry the active site and connect to it.
    case connect
    /// Save the engine's entry if it has none, leave the app where it is,
    /// and say why in the engine's status line.
    case registerOnly(String)
    /// The app is already on the engine and a connection is up or under way.
    case alreadyThere

    /// - Parameters:
    ///   - engineEntryID: the saved entry for the engine's address, if any.
    ///   - wasAdopted: the engine was found running, not started by a Start
    ///     click in this session.
    ///   - activeSiteLabel: the active site's name, for the sentence.
    ///   - connectionUnderWay: a handshake with the active site is in
    ///     flight, or about to be started by the compute choice. A connection
    ///     that merely reads as up does not count: it may describe an engine
    ///     that has since gone, and asking again costs one request.
    public static func decision(
        activeWorkspace: ClusterConnectionStore.Workspace,
        engineEntryID: ClusterConnectionStore.ServerEntry.ID?,
        wasAdopted: Bool,
        activeSiteLabel: String,
        connectionUnderWay: Bool
    ) -> LocalEngineAutoConnect {
        switch activeWorkspace {
        case .server(let activeID):
            // Never take over a different active site.
            guard activeID == engineEntryID else {
                return .registerOnly(
                    "not auto-connected: \(activeSiteLabel) is the active "
                        + "site — pick the local server in the Site menu to "
                        + "switch")
            }
            return connectionUnderWay ? .alreadyThere : .connect
        case .local:
            // An engine found running never takes quick start away.
            return wasAdopted
                ? .registerOnly("select it in the Site menu to connect")
                : .connect
        }
    }
}

extension ClusterConnectionStore {

    /// The connection line after the engine on this Mac was stopped.
    public nonisolated static let thisMacEngineStoppedStatus =
        "the engine on this Mac is stopped — start it to connect again"

    /// The engine on this Mac, serving `port`, has stopped. If the app is
    /// connected to that engine the connection is over, and says so: without
    /// this the toolbar went on reading "Connected" to a server that was no
    /// longer there, because nothing asks a server reached by its address
    /// whether it is still up. The app stays on the engine's entry, so
    /// starting it again reconnects. Any other site is left alone, including
    /// a cluster whose tunnel happens to answer on the same local port.
    public func noteThisMacEngineStopped(port: Int) {
        guard case .server = activeWorkspace, let entry = activeServer,
            entry.id == thisMacEngineEntry(port: port)?.id
        else { return }
        capabilities = nil
        remoteState = nil
        remoteInfo = nil
        remoteVariants = []
        activity = nil
        // Stopped on purpose is not a failed connect.
        lastConnectFailure = nil
        status = Self.thisMacEngineStoppedStatus
    }
}

extension ClusterConnectionStore {

    /// The saved entry for the engine this Mac serves on `port`: direct
    /// transport to this Mac's own address, by either of its names. The
    /// engine listens on 127.0.0.1, and an entry typed as `localhost` is the
    /// same engine. One lookup for every place that asks, so the menu, the
    /// compute choice, and the stop notice cannot disagree about which entry
    /// that is: looked up by one spelling only, an entry saved under the
    /// other was recognised when the engine stopped and not when it started.
    /// The active entry wins when more than one matches.
    public func thisMacEngineEntry(port: Int) -> ServerEntry? {
        let matches = servers.filter {
            runsOnThisMac($0) && Self.thisMacEnginePort(urlString: $0.urlString) == port
        }
        return matches.first { $0.id == activeServer?.id } ?? matches.first
    }

    /// The port of an address that names this Mac the way its engine is
    /// reached (`127.0.0.1` or `localhost`), or nil for any other address.
    nonisolated static func thisMacEnginePort(urlString: String) -> Int? {
        let trimmed = urlString.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = endpointURL(from: trimmed),
            let host = url.host()?.lowercased(),
            ["127.0.0.1", "localhost"].contains(host)
        else { return nil }
        return url.port ?? (url.scheme?.lowercased() == "https" ? 443 : 80)
    }
}

/// What the connection menu does as the engine's phase moves: connect once
/// when it comes up, and end the connection when an engine that WAS up is
/// gone. Kept as a value so the rule is tested and not view code.
public struct LocalEngineEpisode: Equatable, Sendable {
    /// The engine has been running since it was last idle.
    public private(set) var wasUp = false
    private var autoConnectTried = false
    /// The phase seen last. A view is told of a change once per update, so
    /// phases that come and go inside one turn of the main actor are never
    /// seen: an engine picked up and stopped at once shows idle, stopping,
    /// idle, with no running between.
    private var last: LocalServerController.Phase = .idle

    public init() {}

    public struct Step: Equatable, Sendable {
        /// The engine has just come up: decide whether to connect to it.
        public var autoConnect: Bool
        /// An engine that was up is gone: its connection is over.
        public var engineGone: Bool
    }

    public mutating func observe(_ phase: LocalServerController.Phase) -> Step {
        let previous = last
        last = phase
        switch phase {
        case .running:
            wasUp = true
            // Once per episode. A stop that failed returns to running, and
            // must not run the connect again over the sentence that says so.
            guard !autoConnectTried else {
                return Step(autoConnect: false, engineGone: false)
            }
            autoConnectTried = true
            return Step(autoConnect: true, engineGone: false)
        case .idle:
            // Only an engine that had been up. A start that never got going,
            // or one stopped while it was still installing, ends no
            // connection: the app may be on another engine at that address.
            let gone = wasUp
            wasUp = false
            autoConnectTried = false
            return Step(autoConnect: false, engineGone: gone)
        case .stopping:
            // Only a running engine, or one still starting, can be stopped.
            // Not from starting, so it was running, seen or not: the setup
            // sheet picks an engine up and stops it in one turn.
            // Its one connect is spent too: a stop that then fails returns
            // to running, and must not connect over the sentence saying so.
            if previous != .starting {
                wasUp = true
                autoConnectTried = true
            }
            return Step(autoConnect: false, engineGone: false)
        case .starting:
            return Step(autoConnect: false, engineGone: false)
        }
    }
}
