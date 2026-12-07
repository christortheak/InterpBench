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
        let room = limit - more.count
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
    ///   - connectionUnderWay: a connection to the active site is up, in
    ///     flight, or about to be started by the compute choice.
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
            runsOnThisMac(entry), entry.hostLabel == "127.0.0.1:\(port)"
                || entry.hostLabel == "localhost:\(port)"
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
