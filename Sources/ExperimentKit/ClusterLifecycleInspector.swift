import Foundation

// =============================================================================
// Inspection: site → `ClusterObservedState` (CLUSTER-CLI-LIFECYCLE-PLAN §7.2).
//
// Inspection is ALWAYS allowed and never mutates anything remote. Every
// external probe here is behind a seam — the shell, the HTTP endpoint, the
// forward, the secret store, and the clock — so the entire observation model
// is reachable from a test with no ssh, no sockets, and no Keychain.
// =============================================================================

// MARK: - Tunnel control seam

public struct ClusterTunnelOpenOutcome: Sendable, Equatable {
    public var observation: ClusterTunnelObservation
    public var message: String
    /// The forward identity that was installed or adopted (§7.7).
    public var forwardIdentity: String?
    /// False when an already-correct forward was ADOPTED rather than opened —
    /// opening an already-correct forward must be a no-op.
    public var changed: Bool
    /// The exit code of the `ssh -O forward` that did not install the
    /// forward. Nil for every other outcome. 255 is ssh's own, and says that
    /// the session the forward rides on was lost.
    public var commandExitCode: Int32?
    /// The port is held by a forward the Mac app records as its own, and
    /// this is what that record says of it. Nil for every other outcome.
    public var appForward: AppForward?
    /// The forward is up and was left as it is, and what answers behind it
    /// is not this site's server: this is what answered. Nil for every
    /// other outcome. The forward is not at fault, so the outcome is a
    /// forward that is up, and a caller that reports the forward alone says
    /// this beside it.
    public var notThisSitesServer: String?
    /// The port is held by another site's command-line forward, and the
    /// forward was not adopted, whatever answered through it. Waiting
    /// changes nothing, and the message says what frees the port. False for
    /// every other outcome.
    public var heldByAnotherSitesForward: Bool

    /// What the Mac app's own forward record says of a listener that did not
    /// answer as a SteerLab server, and that no command-line record names.
    /// The command line reads that record and never acts on the forward.
    public enum AppForward: Sendable, Equatable {
        /// The forward points where this site's server is now. The server
        /// behind it does not answer yet, and a later open adopts the forward
        /// once it does. A wait.
        case awaitsItsServer
        /// The forward points at another node, or another port, on this
        /// site's own host. Waiting changes nothing, and the forward is the
        /// app's to close.
        case pointsElsewhere
        /// The forward goes through another site's host: it serves that
        /// site. Waiting changes nothing, and closing it ends the app's
        /// connection to that site.
        case servesAnotherSite

        /// The act in the app that frees the port: the start of a repair,
        /// and a next action's detail. Nil for the wait. It names no SSH
        /// session and no process.
        public var actInTheApp: String? {
            switch self {
            case .awaitsItsServer: nil
            case .pointsElsewhere: ClusterTunnelOpenOutcome.closeTheAppForward
            case .servesAnotherSite: ClusterTunnelOpenOutcome.endTheAppsOtherConnection
            }
        }
    }

    /// Where the app's menu has no Disconnect to choose.
    private static let whereThereIsNoDisconnect =
        "Where that menu has no Disconnect, an earlier run of the app left the forward "
        + "open: select the SSH site the forward was for, choose Connect, which cancels "
        + "the forward that was left before it opens one, and then choose Disconnect"

    /// What closes the app's forward, as the app labels the act: the end of
    /// a repair. It names no SSH session and no process.
    public static let closeTheAppForward =
        "In the Mac app, choose Disconnect in the connection menu (the toolbar menu "
        + "that shows the connection's state), which closes the app's forward. "
        + whereThereIsNoDisconnect

    /// The same act where the forward serves another site: it says what
    /// Disconnect ends.
    public static let endTheAppsOtherConnection =
        "The Mac app is connected to another site through this forward. In the Mac "
        + "app, choose Disconnect in the connection menu (the toolbar menu that shows "
        + "the connection's state), which ends the app's connection to that site "
        + "through the forward and frees the port. " + whereThereIsNoDisconnect

    public init(
        observation: ClusterTunnelObservation, message: String,
        forwardIdentity: String? = nil, changed: Bool = false,
        commandExitCode: Int32? = nil, appForward: AppForward? = nil,
        notThisSitesServer: String? = nil, heldByAnotherSitesForward: Bool = false
    ) {
        self.observation = observation
        self.message = message
        self.forwardIdentity = forwardIdentity
        self.changed = changed
        self.commandExitCode = commandExitCode
        self.appForward = appForward
        self.notThisSitesServer = notThisSitesServer
        self.heldByAnotherSitesForward = heldByAnotherSitesForward
    }
}

/// Owning the local forward as an app/CLI PEER contract: either process may
/// create one, and the other adopts it rather than adding a second.
public protocol ClusterTunnelControlling: Sendable {
    /// What the persisted forward for this site currently is. `targetHost` is
    /// the CURRENT daemon host, when one is known: a persisted forward whose
    /// recorded target disagrees with it is stale, not up — a listening local
    /// port says nothing about which node it forwards to (§7.7).
    func observe(
        site: ClusterSiteProfile, persistedPort: Int?, targetHost: String?
    ) async -> ClusterTunnelObservation
    /// Install or adopt the forward. Adoption must verify both the forward's
    /// recorded target and the HTTP server identity through it (§7.7) — a
    /// listener that fails the identity probe is never "the existing forward".
    func open(
        site: ClusterSiteProfile, targetHost: String, persistedPort: Int?
    ) async -> ClusterTunnelOpenOutcome
    /// Cancel SteerLab's exact forward — never anything else's. Returns a
    /// human-readable error when the forward was NOT verifiably removed
    /// (a ControlMaster cancel whose spec mismatches fails with "port not
    /// forwarded" and must never read as success), or nil once the listener
    /// is actually gone.
    @discardableResult
    func close(site: ClusterSiteProfile, localPort: Int, targetHost: String) async -> String?
}

// MARK: - Persisted forward records (§7.7)

/// Durable record of the forward SteerLab itself installed for a site — the
/// half of §7.7 a listening port cannot carry: WHICH node the forward targets,
/// and the exact `-L` spec (bind-address form included) a later cancel must
/// reuse. The ControlMaster matches cancels by spec string, so a cancel
/// reconstructed with a different target or bind form fails with "port not
/// forwarded" while the real forward lives on.
protocol ClusterForwardRecordStoring: Sendable {
    /// Every site's record, by the site's registry identity.
    func allRecords() -> [String: ClusterTunnel.ForwardRecord]
    func record(forSite identity: String) -> ClusterTunnel.ForwardRecord?
    func save(_ record: ClusterTunnel.ForwardRecord, forSite identity: String)
    func removeRecord(forSite identity: String)
}

/// File-backed store in the shared SteerLab support directory, so a forward
/// installed by one CLI invocation is inspectable — and cancellable by exact
/// spec — from the next one, or from the app.
struct FileClusterForwardRecordStore: ClusterForwardRecordStoring {

    init() {}

    /// Computed per call so the test `rootOverride` applies.
    private var fileURL: URL {
        ClusterSupportPaths.root.appending(component: "cluster-forwards.json")
    }

    private func load() -> [String: ClusterTunnel.ForwardRecord] {
        guard let data = try? Data(contentsOf: fileURL) else { return [:] }
        return (try? ClusterSupportPaths.decoder()
            .decode([String: ClusterTunnel.ForwardRecord].self, from: data)) ?? [:]
    }

    private func store(_ records: [String: ClusterTunnel.ForwardRecord]) {
        guard let data = try? ClusterSupportPaths.encoder().encode(records) else { return }
        try? ClusterSupportPaths.writeAtomically(data, to: fileURL)
    }

    func allRecords() -> [String: ClusterTunnel.ForwardRecord] { load() }

    func record(forSite identity: String) -> ClusterTunnel.ForwardRecord? {
        load()[identity]
    }

    func save(_ record: ClusterTunnel.ForwardRecord, forSite identity: String) {
        var records = load()
        records[identity] = record
        store(records)
    }

    func removeRecord(forSite identity: String) {
        var records = load()
        records.removeValue(forKey: identity)
        store(records)
    }
}

// MARK: - The Mac app's own forward record (read only)

/// The forward a SteerLab app on this Mac records as its own.
///
/// The app keeps one record, of the forward it has open, in its own
/// preferences (`ClusterTunnel.persistedForwardDefaultsKey`). The command
/// line keeps its records in a file of its own, so a forward the app opened
/// is named by no command-line record. Reading the app's record is what tells
/// such a forward from a listener nobody can account for.
///
/// Read only. The command line never cancels the app's forward, never opens
/// one over it, and never writes the app's preferences.
protocol ClusterAppForwardReading: Sendable {
    func appForwards() -> [ClusterTunnel.ForwardRecord]
}

/// Reads the record from the preferences a SteerLab app writes.
///
/// The app writes to its standard domain, which is named after what the app
/// is: a packaged app's is its bundle identifier, and a development build,
/// which has no bundle, uses its executable's name. The command line is
/// another process with another standard domain, so it opens the app's by
/// name, as it does for the saved servers (`ClusterSiteRepository`) and for
/// the update preferences (`UpdateCheckPreferences.forApp`).
struct PreferencesClusterAppForwardReader: ClusterAppForwardReading {

    /// The domains to read, in order.
    let domains: @Sendable () -> [String]
    /// The bytes under `ClusterTunnel.persistedForwardDefaultsKey` in one
    /// domain. Injected, so that no test reads real preferences.
    let data: @Sendable (_ domain: String) -> Data?

    init(
        domains: @escaping @Sendable () -> [String],
        data: @escaping @Sendable (_ domain: String) -> Data?
    ) {
        self.domains = domains
        self.data = data
    }

    /// The reader a command line uses. Nothing is read until a listener has
    /// to be accounted for, and nothing at all during a build script's
    /// launch check, which never touches the researcher's preferences.
    static let live = PreferencesClusterAppForwardReader(
        domains: {
            guard !LaunchCheckMode.isActive else { return [] }
            // The app this command line is bundled in says its own
            // identifier, which a build may have set (`scripts/build-app.sh
            // --bundle-id`). A command line built from a checkout is in no
            // app, and is left with the two names below.
            let bundled = InstallProvenance.resolve().app.flatMap {
                LiveUpdateFileSystem().bundleInfo(at: $0.bundle).identifier
            }
            return appDomains(bundledAppIdentifier: bundled)
        },
        data: { domain in
            // A process whose own identifier is the domain already has it as
            // its standard domain, and cannot open it by name.
            let defaults = Bundle.main.bundleIdentifier == domain
                ? UserDefaults.standard : UserDefaults(suiteName: domain)
            return defaults?.data(forKey: ClusterTunnel.persistedForwardDefaultsKey)
        })

    /// The preference domains a SteerLab app on this Mac may have written its
    /// forward record to: the identifier of the app this command line is
    /// bundled in, where it is in one and the name is a plausible identifier;
    /// the identifier a packaged app has by default; and the name a
    /// development build runs under. Each once.
    static func appDomains(bundledAppIdentifier: String?) -> [String] {
        var seen: Set<String> = []
        let bundled = bundledAppIdentifier.flatMap {
            UpdateSignatureRequirement.isPlausibleBundleIdentifier($0) ? $0 : nil
        }
        return [
            bundled, CommandLineUpdate.packagedBundleIdentifier,
            ClusterConnectionStore.legacyAppDefaultsDomain,
        ].compactMap { $0 }.filter { seen.insert($0).inserted }
    }

    func appForwards() -> [ClusterTunnel.ForwardRecord] {
        domains().compactMap { domain in
            data(domain).flatMap {
                try? JSONDecoder().decode(ClusterTunnel.ForwardRecord.self, from: $0)
            }
        }
    }
}

/// Live implementation over the SAME `ssh -O forward/cancel` commands and the
/// SAME forward-identity rule `ClusterTunnel` uses, so a forward opened by the
/// app is adoptable by the CLI and vice versa.
public struct SSHClusterTunnelController: ClusterTunnelControlling {

    private let runner: any TunnelProcessRunner
    private let endpoint: any ClusterEndpointProbe
    private let forwards: any ClusterForwardRecordStoring
    private let appForwards: any ClusterAppForwardReading

    public init(runner: any TunnelProcessRunner = SystemTunnelProcessRunner()) {
        self.init(
            runner: runner, endpoint: HTTPClusterEndpointProbe(),
            forwards: FileClusterForwardRecordStore(),
            appForwards: PreferencesClusterAppForwardReader.live)
    }

    init(
        runner: any TunnelProcessRunner,
        endpoint: any ClusterEndpointProbe,
        forwards: any ClusterForwardRecordStoring,
        appForwards: any ClusterAppForwardReading
    ) {
        self.runner = runner
        self.endpoint = endpoint
        self.forwards = forwards
        self.appForwards = appForwards
    }

    /// Forward identity = site remote identity + target host + remote port +
    /// local port. Two forwards agreeing on this string ARE the same forward.
    public static func forwardIdentity(
        site: ClusterSiteProfile, targetHost: String, localPort: Int
    ) -> String? {
        guard case .ssh(let host, _, let remotePort, _) = site.transport else { return nil }
        let trimmed = host.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return "ssh://\(trimmed)/\(targetHost):\(remotePort)->127.0.0.1:\(localPort)"
    }

    private func record(
        site: ClusterSiteProfile, targetHost: String, localPort: Int
    ) -> ClusterTunnel.ForwardRecord? {
        guard case .ssh(let host, let proxyJump, let remotePort, _) = site.transport
        else { return nil }
        return ClusterTunnel.ForwardRecord(
            host: host.trimmingCharacters(in: .whitespacesAndNewlines),
            proxyJump: proxyJump, localPort: localPort, targetHost: targetHost,
            remotePort: remotePort)
    }

    public func observe(
        site: ClusterSiteProfile, persistedPort: Int?, targetHost: String?
    ) async -> ClusterTunnelObservation {
        var masters: [String: Master] = [:]
        return await examine(
            site: site, persistedPort: persistedPort, targetHost: targetHost,
            known: &masters
        ).observation
    }

    /// A forward that holds this site's remembered port and that is another
    /// site's.
    private enum ForeignHolder: Equatable {
        /// Another site's command-line record names the port, and it does
        /// not lead to this site's server. `listens` is whether the SSH
        /// session for its host is the process that listens on the port.
        /// Where that is not known, the session is alive, and the records
        /// are all that says whose the forward is.
        case anotherSite(ClusterTunnel.ForwardRecord, listens: Bool)
        /// A record of the Mac app's names the port and goes through
        /// another site's host.
        case app(ClusterTunnel.ForwardRecord)
    }

    /// Whether `forward` leads to this site's server: the same SSH host and
    /// remote port, and the same node where the node is known.
    private static func leadsHere(
        _ forward: ClusterTunnel.ForwardRecord, site: ClusterSiteProfile,
        targetHost: String?
    ) -> Bool {
        guard case .ssh(let host, _, let remotePort, _) = site.transport else { return false }
        return named(forward.host).lowercased() == named(host).lowercased()
            && forward.remotePort == remotePort
            && (targetHost == nil || forward.targetHost == targetHost)
    }

    /// The forward on `port` where it is another site's, or nil.
    ///
    /// A listening port says nothing about where it leads, and two SSH sites
    /// that take turns can come to remember the same local port: the second
    /// opens its forward on the port the first one's closed forward left
    /// free. A SteerLab server answers through such a forward, and it is the
    /// other site's. So before the port is read as this site's forward, the
    /// records that name it are read, and then the process that listens.
    ///
    /// No other site's command-line record names the port, and no record of
    /// the app's that goes through another host does: nil, with no command
    /// run. This is every site that is used alone.
    ///
    /// Otherwise, first by the process that listens (`listeners`). A forward
    /// that SteerLab opens is held by the SSH session for its host, and `ssh
    /// -O check` gives that session's process id. So a record whose session
    /// is a process that listens on the port is the record of the forward
    /// there. Nothing clears a record when its forward goes, so two records
    /// can name one port with both sessions alive (this site's own, left
    /// from an earlier forward, and the other site's, whose forward took the
    /// port since), and only the process tells them apart. In order:
    ///
    /// 1. This site's own record, whose session listens: nil.
    /// 2. A record of the app's that leads to this site's server, whose
    ///    session listens: nil. That forward is one to adopt.
    /// 3. Another site's record, whose session listens: that forward, unless
    ///    it leads to this site's server (a second profile of one server).
    /// 4. A record of the app's through another host, whose session
    ///    listens: that forward.
    ///
    /// Where no record's session is known to listen (`lsof` showed nothing,
    /// a session's answer gave no process id, or what listens is none of
    /// them), the records alone are read (`foreignHolderByTheRecords`).
    ///
    /// The commands are `lsof`, once, and `ssh -O check`, once for each
    /// host. Both read this Mac and make no connection.
    private func foreignHolder(
        site: ClusterSiteProfile, port: Int, targetHost: String?,
        known: inout [String: Master]
    ) async -> ForeignHolder? {
        guard case .ssh(let host, _, _, _) = site.transport else { return nil }
        let siteHost = Self.named(host).lowercased()
        let identity = site.registryIdentity
        let others = forwards.allRecords()
            .filter { $0.key != identity && $0.value.localPort == port }
            .sorted { $0.key < $1.key }
            .map(\.value)
        let apps = appForwards.appForwards().filter { $0.localPort == port }
        let appsElsewhere = apps.filter { Self.named($0.host).lowercased() != siteHost }
        guard !others.isEmpty || !appsElsewhere.isEmpty else { return nil }
        let own = identity.flatMap { forwards.record(forSite: $0) }
            .flatMap { $0.localPort == port ? $0 : nil }

        let listening = await listeners(port: port)
        if !listening.isEmpty {
            if let own, await listens(own.host, among: listening, known: &known) {
                return nil
            }
            for record in apps
            where Self.leadsHere(record, site: site, targetHost: targetHost) {
                if await listens(record.host, among: listening, known: &known) {
                    return nil
                }
            }
            for other in others {
                if await listens(other.host, among: listening, known: &known) {
                    return Self.leadsHere(other, site: site, targetHost: targetHost)
                        ? nil : .anotherSite(other, listens: true)
                }
            }
            for record in appsElsewhere {
                if await listens(record.host, among: listening, known: &known) {
                    return .app(record)
                }
            }
        }
        // The records alone read a record of the app's as another site's
        // only where every one that names the port goes through another
        // host, as they did before the process was asked.
        return await foreignHolderByTheRecords(
            site: site, port: port, targetHost: targetHost, own: own,
            othersName: !others.isEmpty, apps: apps,
            appsElsewhere: appsElsewhere.count == apps.count ? appsElsewhere : [],
            known: &known)
    }

    /// The same question by the records alone, where the process that
    /// listens did not settle it.
    ///
    /// - This site's own record names the port and its SSH master is alive:
    ///   nil. The forward is this command line's as far as the records say.
    /// - Another site's command-line record names it, with its master
    ///   alive, and does not lead to this site's server: that forward.
    ///   Unless a record of the app's names the port, leads to this site's
    ///   server, and has its master alive. The other site's record can be a
    ///   leftover whose master is alive again, while what listens is the
    ///   app's forward for this site, which is one to adopt.
    /// - Otherwise, every record of the app's that names the port goes
    ///   through another host, and one of them has its master alive: that
    ///   forward. A record of the app's through this site's own host is not
    ///   one of these, wherever it points: what answers through it is
    ///   adopted, as before.
    private func foreignHolderByTheRecords(
        site: ClusterSiteProfile, port: Int, targetHost: String?,
        own: ClusterTunnel.ForwardRecord?, othersName: Bool,
        apps: [ClusterTunnel.ForwardRecord],
        appsElsewhere: [ClusterTunnel.ForwardRecord], known: inout [String: Master]
    ) async -> ForeignHolder? {
        guard othersName || !appsElsewhere.isEmpty else { return nil }
        if let own, await masterIsAlive(host: own.host, known: &known) { return nil }
        if let other = await anotherSitesForward(site: site, port: port, known: &known),
            other.masterIsAlive
        {
            if Self.leadsHere(other.record, site: site, targetHost: targetHost) {
                return nil
            }
            for record in apps
            where Self.leadsHere(record, site: site, targetHost: targetHost) {
                if await masterIsAlive(host: record.host, known: &known) { return nil }
            }
            return .anotherSite(other.record, listens: false)
        }
        for record in appsElsewhere {
            if await masterIsAlive(host: record.host, known: &known) {
                return .app(record)
            }
        }
        return nil
    }

    /// The processes that listen on `port` on this Mac, by process id:
    /// `lsof`, which reads this Mac's own table and makes no connection.
    /// Empty where it cannot be run or shows none (it does not show a
    /// listener of another account's).
    private func listeners(port: Int) async -> Set<Int> {
        let result = await runner.run(
            Self.lsofExecutablePath, arguments: Self.listenerArguments(port: port))
        guard result.exitCode == 0 else { return [] }
        return Set(
            result.standardOutput.split(whereSeparator: \.isNewline).compactMap {
                $0.first == "p" ? Int($0.dropFirst()) : nil
            })
    }

    static let lsofExecutablePath = "/usr/sbin/lsof"

    /// `lsof` for what listens on a TCP port: one `p<process id>` line for
    /// each process (`-Fp`), with no name lookups (`-nP`).
    static func listenerArguments(port: Int) -> [String] {
        ["-nP", "-iTCP:\(port)", "-sTCP:LISTEN", "-Fp"]
    }

    /// Whether the SSH session for `host` is one of the processes that
    /// listen on the port (`listening`). False where the session is not
    /// alive, or its answer gave no process id.
    private func listens(
        _ host: String, among listening: Set<Int>, known: inout [String: Master]
    ) async -> Bool {
        guard let processID = await master(host: host, known: &known).processID
        else { return false }
        return listening.contains(processID)
    }

    /// What an observation says of such a forward.
    private static func said(_ holder: ForeignHolder) -> String {
        switch holder {
        case .anotherSite(let record, let listens):
            "another site's forward: this command line's forward to "
                + "\(record.targetHost):\(record.remotePort) through "
                + "\(named(record.host)), whose SSH session is "
                + (listens ? "what listens on the port" : "alive")
        case .app(let record):
            "the Mac app's forward, which serves another site: it points at "
                + "\(record.targetHost):\(record.remotePort) through \(named(record.host))"
        }
    }

    /// What `open` answers for such a forward, with what answered through
    /// it. It is not this site's forward, so it is not adopted, and nothing
    /// is done to it.
    private static func notAdopted(
        _ holder: ForeignHolder, site: ClusterSiteProfile, targetHost: String,
        port: Int, answer: ClusterEndpointProbeResult
    ) -> ClusterTunnelOpenOutcome {
        var here = targetHost
        if case .ssh(let host, _, let remotePort, _) = site.transport {
            here = "\(targetHost):\(remotePort) through \(named(host))"
        }
        let detail = answer.detail.flatMap { $0.isEmpty ? nil : " (\($0))" } ?? ""
        let answered = answer.reachable || answer.authFailed
        if case .app(let record) = holder, !answered {
            // The words this case has always had (`appForwardOutcome`).
            let message = "127.0.0.1:\(port) is held by the Mac app's forward, which "
                + "serves another site: it points at \(record.targetHost):"
                + "\(record.remotePort) through \(named(record.host)). That is not "
                + "where this site's server is now (\(here)), and nothing answers as a "
                + "SteerLab server through it\(detail)."
            return ClusterTunnelOpenOutcome(
                observation: .conflicted(localPort: port, reason: message),
                message: message, appForward: .servesAnotherSite)
        }
        let answers: String
        if answer.reachable {
            answers = "A SteerLab server answers through it"
        } else if answer.authFailed {
            answers = "A server answers through it, and refuses a request made without "
                + "a token" + (answer.httpStatus.map { " (HTTP \($0))" } ?? "")
        } else if answer.failureClass == .answeredAsSomethingElse {
            answers = "What answers through it is not a SteerLab server in working "
                + "order\(detail)"
        } else if answer.httpStatus != nil {
            // An HTTP answer that a wait may change (a gateway's 502, say):
            // something answered, and it was not a SteerLab server.
            answers = "No SteerLab server answers through it\(detail)"
        } else {
            answers = "Nothing answered through it\(detail)"
        }
        let message = "127.0.0.1:\(port) is held by \(said(holder)). \(answers), and "
            + "this site's server is at \(here). The forward was not adopted for this "
            + "site, and was left as it is."
        switch holder {
        case .anotherSite(_, let listens):
            return ClusterTunnelOpenOutcome(
                observation: .conflicted(localPort: port, reason: message),
                message: message
                    + whatFreesThePort(
                        isThisSitesOwn: site.preferredLocalPort == port, listens: listens),
                heldByAnotherSitesForward: true)
        case .app:
            return ClusterTunnelOpenOutcome(
                observation: .conflicted(localPort: port, reason: message),
                message: message, appForward: .servesAnotherSite)
        }
    }

    /// What frees a port that another site's command-line forward holds:
    /// the end of `notAdopted`'s message.
    ///
    /// Each SSH site has a port of its own (`preferredLocalPort`, a hash of
    /// its host), and comes to remember another only by opening its forward
    /// on one. Two sites stop meeting on a port once the one that is not on
    /// its own port forgets it, and `cluster disconnect` is the verb that
    /// clears the port a site remembers. `cluster tunnel close` alone leaves
    /// it remembered, and the two would change places.
    ///
    /// - The port is not this site's own: this site forgets it. Nothing is
    ///   done to the other forward.
    /// - The port is this site's own: the other site forgets it, which
    ///   closes its forward. Where the records are all that says the forward
    ///   is that site's (`listens` false), the sentence says so.
    private static func whatFreesThePort(isThisSitesOwn: Bool, listens: Bool) -> String {
        guard isThisSitesOwn else {
            return " `steerlab-cli cluster disconnect` for this site clears the port it "
                + "remembers, and a repeat then opens this site's own forward on "
                + "another port. The other forward stays as it is."
        }
        return (listens ? " " : " Where that forward is what holds the port, ")
            + "`steerlab-cli cluster disconnect` for the site that forward serves closes "
            + "it and clears the port that site remembers, and a repeat then opens this "
            + "site's own forward."
    }

    /// The observation, and the forward that holds the port where it is
    /// another site's. `known` is the answers to `ssh -O check` so far, which
    /// `open` goes on using.
    private func examine(
        site: ClusterSiteProfile, persistedPort: Int?, targetHost: String?,
        known: inout [String: Master]
    ) async -> (observation: ClusterTunnelObservation, holder: ForeignHolder?) {
        guard site.isSSHTransport else { return (.notApplicable, nil) }
        guard let persistedPort else { return (.absent, nil) }
        // A port that is FREE to bind has nothing listening: the forward we
        // remembered is gone.
        let free = await runner.isLocalPortFree(persistedPort)
        if free {
            return (
                .stale(localPort: persistedPort, reason: "nothing is listening on the port"),
                nil
            )
        }
        // A forward that is another site's, by the process that listens
        // or by the records, is not read as this site's: no endpoint is
        // derived from it, so nothing is asked through it with this site's
        // token, and `open` does not adopt it. This is asked before this
        // site's own record is read for where it points: a record of this
        // site's that names another node is a leftover where the forward is
        // another site's, and reading it as a stale forward of this site's
        // sent `open` to cancel it, which fails, with no word of whose the
        // port is.
        if let holder = await foreignHolder(
            site: site, port: persistedPort, targetHost: targetHost, known: &known)
        {
            return (
                .conflicted(localPort: persistedPort, reason: Self.said(holder)), holder
            )
        }
        // A busy port is not yet a correct forward: after a controller
        // restart the daemon moves nodes, and the old forward keeps LISTENING
        // locally while targeting a machine the server no longer runs on.
        // The persisted record knows the target; the caller passed where the
        // controller runs NOW.
        if let identity = site.registryIdentity,
            let record = forwards.record(forSite: identity),
            record.localPort == persistedPort,
            let targetHost, !targetHost.isEmpty,
            record.targetHost != targetHost
        {
            return (
                .stale(
                    localPort: persistedPort,
                    reason: "forward targets \(record.targetHost) but the controller "
                        + "now runs on \(targetHost)"),
                nil
            )
        }
        // Our forward as far as this layer can tell — the HTTP identity check
        // settles whether the listener is really ours.
        return (.up(localPort: persistedPort), nil)
    }

    /// Cancel a persisted forward with the EXACT spec it was created with —
    /// the ControlMaster matches cancels by string, so any other bind-address
    /// form or target fails with "port not forwarded" while the forward lives
    /// on. Returns a human-readable error, or nil on success.
    private func cancelExactSpec(_ record: ClusterTunnel.ForwardRecord) async -> String? {
        let result = await runner.run(
            ClusterTunnel.sshExecutablePath,
            arguments: ClusterTunnel.cancelArguments(record))
        guard result.exitCode == 0 else {
            let detail = result.standardError
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return detail.isEmpty ? "ssh -O cancel exited \(result.exitCode)" : detail
        }
        return nil
    }

    /// A host as a message names it: without the account an SSH destination
    /// may begin with.
    private static func named(_ host: String) -> String {
        let trimmed = host.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.split(separator: "@").last.map(String.init) ?? trimmed
    }

    /// What a probe says answered, where it is not this site's server: the
    /// words the observation keeps for the same answer.
    private static func whatAnswered(_ probe: ClusterEndpointProbeResult) -> String {
        probe.detail.flatMap { $0.isEmpty ? nil : $0 }
            ?? "an answer that is not this site's server"
    }

    /// What `ssh -O check` said of the SSH master for a host: whether it is
    /// alive, and its process id where the answer gave one.
    private struct Master: Equatable {
        var alive: Bool
        var processID: Int?
    }

    /// The SSH master for `host`: `ssh -O check`, which asks the control
    /// socket on this Mac and makes no connection. The app's tunnel asks
    /// whether its master is alive the same way.
    private func master(host: String) async -> Master {
        let result = await runner.run(
            ClusterTunnel.sshExecutablePath,
            arguments: ClusterTunnel.controlOptions + ["-O", "check", host])
        guard result.exitCode == 0 else { return Master(alive: false, processID: nil) }
        return Master(
            alive: true,
            processID: Self.masterProcessID(
                inAnswer: result.standardError + "\n" + result.standardOutput))
    }

    /// The process id in ssh's answer to `-O check`, which is "Master
    /// running (pid=1234)". Nil where the answer does not have that form.
    static func masterProcessID(inAnswer answer: String) -> Int? {
        guard let found = answer.range(of: #"pid=[0-9]+"#, options: .regularExpression)
        else { return nil }
        return Int(answer[found].dropFirst("pid=".count))
    }

    /// The same, asked once for each host in one `open`, however many
    /// records name the host. `known` is what has been answered so far.
    private func master(host: String, known: inout [String: Master]) async -> Master {
        let host = host.trimmingCharacters(in: .whitespacesAndNewlines)
        if let answered = known[host] { return answered }
        let answer = await master(host: host)
        known[host] = answer
        return answer
    }

    /// Whether the SSH master for `host` is alive.
    private func masterIsAlive(host: String, known: inout [String: Master]) async -> Bool {
        await master(host: host, known: &known).alive
    }

    /// Another site's command-line record that names `port`, and whether the
    /// SSH master for its host is alive. Nil where no other site's record
    /// names the port.
    ///
    /// Nothing clears a command-line record when its master dies, so such a
    /// record can outlive its forward. One whose master is alive is the
    /// likelier holder of the port. One whose master is not alive cannot be
    /// what listens. Of several, one whose master is alive is given first.
    private func anotherSitesForward(
        site: ClusterSiteProfile, port: Int, known: inout [String: Master]
    ) async -> (record: ClusterTunnel.ForwardRecord, masterIsAlive: Bool)? {
        let identity = site.registryIdentity
        let others = forwards.allRecords()
            .filter { $0.key != identity && $0.value.localPort == port }
            .sorted { $0.key < $1.key }
            .map(\.value)
        guard let first = others.first else { return nil }
        for record in others {
            if await masterIsAlive(host: record.host, known: &known) {
                return (record, true)
            }
        }
        return (first, false)
    }

    /// The records of the Mac app that name `port` and can be believed.
    ///
    /// The app keeps its record until it closes the forward itself, so a
    /// record can outlive the forward. It is believed only where the SSH
    /// master for the record's host is alive: a master that is not alive
    /// cannot hold the app's forward. (The caller does not ask at all where
    /// another site's forward, with its master alive, accounts for the
    /// listener better.) The check is the only command this runs, once for
    /// each host.
    private func believedAppForwards(
        port: Int, known: inout [String: Master]
    ) async -> [ClusterTunnel.ForwardRecord] {
        var believed: [ClusterTunnel.ForwardRecord] = []
        for record in appForwards.appForwards() where record.localPort == port {
            if await masterIsAlive(host: record.host, known: &known) {
                believed.append(record)
            }
        }
        return believed
    }

    /// What to answer where the listener on `port` did not answer as a
    /// SteerLab server, no command-line record names it, and a record of the
    /// Mac app's that can be believed does. Nil where none does.
    ///
    /// The app's forward points where this site's server is now (the same
    /// SSH host, node, and remote port): where nothing answers yet, the
    /// server is most likely still starting, and a later open adopts the
    /// forward once it answers. Where something else answers there, waiting
    /// changes nothing and the forward is not at fault: it is left as it is,
    /// and the registration says what answered. The forward points anywhere
    /// else: the port is the app's, waiting changes nothing, and the message
    /// says where the forward points, and whether it serves another site. In
    /// no case is the forward cancelled or another opened over it.
    private func appForwardOutcome(
        site: ClusterSiteProfile, targetHost: String, port: Int,
        probe: ClusterEndpointProbeResult, known: inout [String: Master]
    ) async -> ClusterTunnelOpenOutcome? {
        guard case .ssh(let host, _, let remotePort, _) = site.transport else { return nil }
        let held = await believedAppForwards(port: port, known: &known)
        guard let first = held.first else { return nil }
        let siteHost = Self.named(host).lowercased()
        func isThisSitesServer(_ forward: ClusterTunnel.ForwardRecord) -> Bool {
            Self.named(forward.host).lowercased() == siteHost
                && forward.targetHost == targetHost && forward.remotePort == remotePort
        }
        let said = probe.detail.flatMap { $0.isEmpty ? nil : " (\($0))" } ?? ""
        if held.contains(where: isThisSitesServer) {
            let pointsHere = "the forward on 127.0.0.1:\(port) is the Mac app's, and it "
                + "points at \(targetHost):\(remotePort), where this site's server is "
                + "now. "
            if probe.failureClass == .answeredAsSomethingElse {
                return ClusterTunnelOpenOutcome(
                    observation: .up(localPort: port),
                    message: pointsHere + "What answers there is not this site's "
                        + "server\(said). The forward was left as it is.",
                    forwardIdentity: Self.forwardIdentity(
                        site: site, targetHost: targetHost, localPort: port),
                    changed: false,
                    notThisSitesServer: Self.whatAnswered(probe))
            }
            let message = pointsHere + "The server behind it does not answer yet\(said). "
                + "A repeat adopts the forward once the server answers."
            return ClusterTunnelOpenOutcome(
                observation: .conflicted(localPort: port, reason: message),
                message: message, appForward: .awaitsItsServer)
        }
        let otherHost = Self.named(first.host)
        let anotherSite = otherHost.lowercased() != siteHost
        let message = "127.0.0.1:\(port) is held by the Mac app's forward, which "
            + (anotherSite
                ? "serves another site: it points at \(first.targetHost):"
                    + "\(first.remotePort) through \(otherHost)"
                : "points at \(first.targetHost):\(first.remotePort)")
            + ". That is not where this site's server is now (\(targetHost):\(remotePort)"
            + (anotherSite ? " through \(Self.named(host))" : "")
            + "), and nothing answers as a SteerLab server through it\(said)."
        return ClusterTunnelOpenOutcome(
            observation: .conflicted(localPort: port, reason: message),
            message: message,
            appForward: anotherSite ? .servesAnotherSite : .pointsElsewhere)
    }

    public func open(
        site: ClusterSiteProfile, targetHost: String, persistedPort: Int?
    ) async -> ClusterTunnelOpenOutcome {
        guard site.isSSHTransport else {
            return ClusterTunnelOpenOutcome(
                observation: .notApplicable, message: "direct transport — no tunnel needed")
        }
        let identity = site.registryIdentity
        if let persistedPort {
            // The answers to `ssh -O check` are kept for the whole of this
            // open, so a host is asked once however often it is named.
            var masters: [String: Master] = [:]
            let (observation, holder) = await examine(
                site: site, persistedPort: persistedPort, targetHost: targetHost,
                known: &masters)
            switch observation {
            case .up, .conflicted:
                // §7.7: "Before adoption, verify both the SSH forward and the
                // HTTP server identity." A listening port whose listener is
                // not our server is a conflict, not an existing forward — the
                // live failure mode is a half-cancelled mux forward that
                // keeps the listener while the claim "tunnel open" is false.
                // An HTTP 401 or 403 is a server ANSWERING through the
                // forward, so the forward is adopted behind either, and a
                // token is the registration step's matter, not the tunnel's.
                // A refusal is not the engine's description of itself, so
                // the sentence says what happened, and "server identity
                // verified" is kept for the description.
                let answer = await endpoint.probe(
                    baseURL: ClusterSiteProfile.localhostBaseURL(port: persistedPort),
                    token: nil)
                if let holder {
                    // The process that listens, or the records, say that the
                    // forward is another site's. Where a server answers, it
                    // is that site's server: adopting the forward would
                    // register that server as this site's, and the next step
                    // would show it this site's token. Where none does, or
                    // what answers is not a SteerLab server, the port is the
                    // other forward's all the same. This site's own record,
                    // if it names the port, is then a leftover: it is not
                    // called this site's forward, and it is not cancelled or
                    // installed over.
                    return Self.notAdopted(
                        holder, site: site, targetHost: targetHost,
                        port: persistedPort, answer: answer)
                }
                if answer.reachable || answer.authFailed {
                    let how = answer.reachable
                        ? "server identity verified"
                        : "a server answers through it, and refuses a request made "
                            + "without a token" + (answer.httpStatus.map { ": HTTP \($0)" } ?? "")
                    return ClusterTunnelOpenOutcome(
                        observation: .up(localPort: persistedPort),
                        message: "adopted the existing forward on "
                            + "127.0.0.1:\(persistedPort) (\(how))",
                        forwardIdentity: Self.forwardIdentity(
                            site: site, targetHost: targetHost, localPort: persistedPort),
                        changed: false)
                }
                guard let identity,
                    let record = forwards.record(forSite: identity),
                    record.localPort == persistedPort
                else {
                    // This site's command-line record does not name the
                    // listener. Two other records may: another site's
                    // command-line record, and the Mac app's own record of
                    // the forward it opened. Each is read, and the forward
                    // is left alone whatever they say.
                    let other = await anotherSitesForward(
                        site: site, port: persistedPort, known: &masters)
                    // Another site's forward whose master is alive is the
                    // likelier holder of the port, and the app's record is
                    // then an old one. One whose master is not alive holds
                    // nothing, and does not stand in the app's record's way.
                    if other?.masterIsAlive != true,
                        let held = await appForwardOutcome(
                            site: site, targetHost: targetHost, port: persistedPort,
                            probe: answer, known: &masters)
                    {
                        return held
                    }
                    // What holds a port that no forward accounts for is
                    // usually an SSH session's forward, so the words never
                    // steer anyone to end a session: find what listens
                    // first, and cancel a forward, not the session it is in.
                    let failed = "the listener on 127.0.0.1:\(persistedPort) failed "
                        + "the server identity probe (\(answer.detail ?? "no answer"))"
                    let findWhatListens = "Find what listens on the port first "
                        + "(`lsof -nP -iTCP:\(persistedPort) -sTCP:LISTEN`). Where it is "
                        + "an SSH session's forward, cancel that forward and leave the "
                        + "session open."
                    let reason: String
                    if let other {
                        // A record does name the port, and it is another
                        // site's: the message says so, and what it says.
                        let anothers = ", and the SteerLab forward record that names the "
                            + "port is another site's: this command line's forward to "
                            + "\(other.record.targetHost):\(other.record.remotePort) "
                            + "through \(Self.named(other.record.host)), whose SSH "
                        reason = failed + anothers
                            + (other.masterIsAlive
                                ? "session is alive. That forward is the likely holder of "
                                    + "the port, and it was left as it is."
                                : "session is not alive, so that forward is not what "
                                    + "listens. " + findWhatListens)
                    } else {
                        reason = failed + " and no SteerLab forward record names it. "
                            + findWhatListens
                    }
                    return ClusterTunnelOpenOutcome(
                        observation: .conflicted(
                            localPort: persistedPort, reason: reason),
                        message: reason)
                }
                // This command line's own record is believed only where the
                // SSH master for its host is alive. Nothing clears a record
                // when its master dies, so a record can outlive its forward,
                // and something else may listen on the port since. Where the
                // master is not alive, the path is the repair below, whose
                // cancel fails and says so.
                if answer.failureClass == .answeredAsSomethingElse,
                    await masterIsAlive(host: record.host, known: &masters)
                {
                    // This command line's own forward, to where the
                    // controller is now (a record with another target reads
                    // stale, above), carries HTTP, and what answers there is
                    // not this site's server. Cancelling it and installing
                    // it again would change nothing, and every repeat would
                    // do it again. It is left as it is, and the registration
                    // says what answered.
                    return ClusterTunnelOpenOutcome(
                        observation: .up(localPort: persistedPort),
                        message: "the forward on 127.0.0.1:\(persistedPort) is this "
                            + "command line's own, and it points at \(record.targetHost):"
                            + "\(record.remotePort), where this site's server is now. "
                            + "What answers there is not this site's server"
                            + (answer.detail.map { " (\($0))" } ?? "")
                            + ". The forward was left as it is.",
                        forwardIdentity: Self.forwardIdentity(
                            site: site, targetHost: targetHost, localPort: persistedPort),
                        changed: false,
                        notThisSitesServer: Self.whatAnswered(answer))
                }
                // Repair: cancel OUR forward by its exact recorded spec, then
                // reinstall. A failed cancel with the listener still there is
                // an error to surface, never a success to build on.
                if let cancelError = await cancelExactSpec(record) {
                    let reason = "could not cancel the stale forward on "
                        + "127.0.0.1:\(persistedPort): \(cancelError)"
                    return ClusterTunnelOpenOutcome(
                        observation: .conflicted(
                            localPort: persistedPort, reason: reason),
                        message: reason)
                }
                forwards.removeRecord(forSite: identity)
            case .stale(let port, _):
                // Either nothing listens (the forward died with its ssh
                // master) or the live forward targets a node the controller
                // left. Cancel any recorded forward by exact spec before
                // reinstalling; a failure only counts when the listener is
                // actually still there to fight over.
                if let identity,
                    let record = forwards.record(forSite: identity),
                    record.localPort == port
                {
                    let listening = !(await runner.isLocalPortFree(port))
                    if let cancelError = await cancelExactSpec(record), listening {
                        let reason = "could not cancel the stale forward on "
                            + "127.0.0.1:\(port): \(cancelError)"
                        return ClusterTunnelOpenOutcome(
                            observation: .conflicted(localPort: port, reason: reason),
                            message: reason)
                    }
                    forwards.removeRecord(forSite: identity)
                }
            case .absent, .notApplicable:
                break
            }
        }
        let preferred = persistedPort ?? site.preferredLocalPort ?? 8700
        guard let localPort = await ClusterTunnel.firstFreeLocalPort(
            from: preferred, runner: runner)
        else {
            return ClusterTunnelOpenOutcome(
                observation: .conflicted(
                    localPort: preferred, reason: "no free local port near \(preferred)"),
                message: "no free local port near \(preferred)")
        }
        guard let forward = record(
            site: site, targetHost: targetHost, localPort: localPort)
        else {
            return ClusterTunnelOpenOutcome(
                observation: .absent, message: "site has no SSH host configured")
        }
        let result = await runner.run(
            ClusterTunnel.sshExecutablePath,
            arguments: ClusterTunnel.forwardArguments(forward))
        guard result.exitCode == 0 else {
            let detail = result.standardError
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let message = detail.isEmpty
                ? "could not install the SSH forward (exit \(result.exitCode))"
                : "could not install the SSH forward: \(detail)"
            // ssh's own exit code: the master the forward is asked of is
            // gone. Said as that, after what ssh itself said.
            return ClusterTunnelOpenOutcome(
                observation: .conflicted(
                    localPort: localPort,
                    reason: detail.isEmpty
                        ? "ssh -O forward exited \(result.exitCode)" : detail),
                message: ClusterCommandWords.sessionWasLost(result.exitCode)
                    ? ClusterCommandWords.appending(
                        ClusterCommandWords.sessionLost, to: message)
                    : message,
                commandExitCode: result.exitCode)
        }
        // The record is what makes the forward repairable later: the exact
        // spec for a future cancel, and the target the next observation
        // compares against wherever the controller then runs.
        if let identity = site.registryIdentity {
            forwards.save(forward, forSite: identity)
        }
        // The forward was installed, so nothing listened on the port: every
        // other site's record that names the port is of a forward that is
        // gone, and is removed. Left there, such a record could not be told
        // from a live one where both sites go through one SSH host (one
        // session holds either forward, so the process that listens does not
        // say which), and the site it belongs to would read this forward as
        // its own.
        for (key, other) in forwards.allRecords()
        where key != site.registryIdentity && other.localPort == localPort {
            forwards.removeRecord(forSite: key)
        }
        return ClusterTunnelOpenOutcome(
            observation: .up(localPort: localPort),
            message: "forward installed on 127.0.0.1:\(localPort)",
            forwardIdentity: Self.forwardIdentity(
                site: site, targetHost: targetHost, localPort: localPort),
            changed: true)
    }

    @discardableResult
    public func close(
        site: ClusterSiteProfile, localPort: Int, targetHost: String
    ) async -> String? {
        // Prefer the persisted record: it holds the exact spec (bind-address
        // form and target) the forward was created with, which is the ONLY
        // spec the ControlMaster will cancel. Reconstructing one from the
        // current daemon host after the controller moved nodes produces a
        // cancel that fails "port not forwarded" while the forward survives.
        let forward: ClusterTunnel.ForwardRecord
        if let identity = site.registryIdentity,
            let persisted = forwards.record(forSite: identity),
            persisted.localPort == localPort
        {
            forward = persisted
        } else if let constructed = record(
            site: site, targetHost: targetHost, localPort: localPort)
        {
            forward = constructed
        } else {
            return "site has no SSH host configured"
        }
        let result = await runner.run(
            ClusterTunnel.sshExecutablePath,
            arguments: ClusterTunnel.cancelArguments(forward))
        // Success is the LISTENER being gone, not the cancel's exit code: a
        // cancel can fail because the forward is already gone (fine), and a
        // cancel can "succeed" while a second same-port forward request keeps
        // the mux listener alive (the live 2026-08-12 failure).
        if !(await runner.isLocalPortFree(localPort)) {
            let detail = result.standardError
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return "the forward on 127.0.0.1:\(localPort) was not removed"
                + (result.exitCode == 0
                    ? " — the cancel reported success but something still listens there"
                    : ": \(detail.isEmpty ? "ssh -O cancel exited \(result.exitCode)" : detail)")
        }
        if let identity = site.registryIdentity {
            forwards.removeRecord(forSite: identity)
        }
        return nil
    }
}

// MARK: - Inspector

/// Produces one `ClusterObservedState` for a site. Read-only by construction:
/// every call it makes is a probe.
public struct ClusterLifecycleInspector: Sendable {

    private let operations: ClusterProvisioningOperations
    private let tunnel: any ClusterTunnelControlling
    private let endpoint: any ClusterEndpointProbe
    private let secrets: any ClusterSecretStore
    private let now: @Sendable () -> Date

    public init(
        operations: ClusterProvisioningOperations,
        tunnel: any ClusterTunnelControlling,
        endpoint: any ClusterEndpointProbe,
        secrets: any ClusterSecretStore = KeychainClusterSecretStore(),
        now: @escaping @Sendable () -> Date = Date.init
    ) {
        self.operations = operations
        self.tunnel = tunnel
        self.endpoint = endpoint
        self.secrets = secrets
        self.now = now
    }

    /// Blocking configuration defects — the site cannot be acted on at all.
    /// Deliberately narrow: the profile schema is permissive on purpose, and
    /// only a genuinely unusable site belongs here.
    public static func configurationProblems(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration
    ) -> [String] {
        var problems: [String] = []
        switch site.transport {
        case .ssh(let host, _, let remotePort, _):
            if host.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                problems.append(
                    "the site has no SSH host — set one before provisioning it")
            }
            if !(1...65_535).contains(remotePort) {
                problems.append("the site's remote port \(remotePort) is not a valid port")
            }
        case .direct:
            break
        }
        if site.isSSHTransport,
            configuration.bootstrapExecutionTarget == .slurmBatch
        {
            if case .slurm = site.scheduler {} else {
                problems.append(
                    "bootstrap is configured to run as a Slurm job, but the site "
                        + "declares no Slurm scheduler")
            }
        }
        return problems
    }

    /// One inspection pass.
    ///
    /// `recordedController` and `recordedValidation` come from the
    /// DURABLE operation store, not from memory: they are what makes a later
    /// CLI invocation able to reconcile work an earlier one submitted. The
    /// first is the controller job the records name last, with what they say
    /// of its life (`ClusterOperationStore.lastController(forSite:)`).
    /// `recordedControllers` is that job and the ones before it, newest
    /// first (`ClusterOperationStore.controllers(forSite:)`), for the count
    /// of jobs in a row that were never seen serving; left out, the count
    /// is of the one job.
    /// Validation is remembered rather than re-run — it is a remote command
    /// whose answer only changes when the environment or the profile does,
    /// and the caller scopes it by the profile hash it was recorded against.
    ///
    /// `recordedDeployIntent` is the same shape of fact from the PER-MACHINE
    /// runtime cache: what this Mac last pushed to the site. The payload
    /// comparison prefers it over the app bundle's own identity, so a site
    /// deployed from a generated payload reads `current` instead of offering a
    /// push that would roll it back (2026-08-24 field report §2.1).
    public func observe(
        site: ClusterSiteRecord,
        configuration: ClusterProvisioningConfiguration,
        recordedController: ClusterControllerHistory? = nil,
        recordedControllers: [ClusterControllerHistory]? = nil,
        recordedValidation: ClusterProfileValidationObservation = .notRun,
        recordedBootstrapPlanHash: String? = nil,
        recordedDeployIntent: ClusterProvisioningOperations.ClusterDeployIntent =
            .init(),
        registrationDuplicates: Int = 1
    ) async -> ClusterObservedState {
        let profile = site.profile
        var state = ClusterObservedState(
            siteID: site.id, siteName: site.displayName,
            siteProfileHash: site.profileHash, observedAt: now())
        // The durable review counts only against the plan this exact site +
        // configuration would render right now.
        if let recordedBootstrapPlanHash,
            let expected = ClusterProvisioningOperations.bootstrapPlanHash(
                site: profile, configuration: configuration)
        {
            state.bootstrapPlanReviewed = recordedBootstrapPlanHash == expected
        }

        let problems = Self.configurationProblems(
            site: profile, configuration: configuration)
        guard problems.isEmpty else {
            state.siteConfiguration = .invalid(problems)
            return state
        }

        // 1. The SSH master. Everything remote depends on it, so a dead master
        //    short-circuits the remote probes rather than emitting a cascade
        //    of misleading "absent" answers.
        state.controlMaster = await operations.checkControlMaster(site: profile)
        let remoteReachable =
            state.controlMaster == .alive || state.controlMaster == .notApplicable

        if profile.isSSHTransport, !remoteReachable {
            let reason = "no SSH ControlMaster — authenticate first"
            state.payload = .unknown(reason: reason)
            state.bootstrap = .unknown(reason: reason)
            state.environmentFile = ClusterEnvironmentFileReport(
                state: .unknown, path: Self.envFile(for: configuration), detail: reason)
            state.profileValidation = recordedValidation
            state.controller = profile.topology == .daemonInJob
                ? .unknown(reason: reason) : .notApplicable
            state.controllerScript = profile.topology == .daemonInJob
                ? .unknown(reason: reason) : .notApplicable
            state.daemonHost = profile.topology == .daemonInJob
                ? .absent : .notApplicable
        } else {
            // 2. Deployment identity, 3. bootstrap environment.
            state.payload = await operations.observePayload(
                site: profile, configuration: configuration,
                intent: recordedDeployIntent)
            state.bootstrap = await operations.observeBootstrap(
                site: profile, configuration: configuration,
                envFile: Self.envFile(for: configuration))
            // 3b. The installed environment file against the profile's render
            //     (public issue #18). `bootstrap: valid` means the file
            //     sources; this is what says whether it holds what the profile
            //     declares. A read and a comparison, never a repair.
            state.environmentFile = await operations.observeEnvironmentFile(
                site: profile, configuration: configuration,
                envFile: Self.envFile(for: configuration))
            // A file that IS installed and does not source is not "absent".
            state.bootstrap = state.bootstrap.reconciled(with: state.environmentFile)
            // 4. Profile validation — remembered, scoped by the caller.
            state.profileValidation = profile.isSSHTransport
                ? recordedValidation : .notApplicable
            // 5/6. Controller job, then the host record it is supposed to own.
            //      Order matters: the host file is read once, and is only
            //      trustworthy in light of what the scheduler then says.
            let daemonHost = await operations.readDaemonHost(site: profile)
            (state.controller, state.controllerQueueReason, state.controllerRunTime) =
                await operations.observeControllerAndReason(
                    site: profile, configuration: configuration,
                    recordedJobID: recordedController?.jobID, history: recordedController,
                    daemonHostPresent: daemonHost != nil, now: state.observedAt)
            state.daemonHost = profile.topology == .daemonInJob
                ? ClusterProvisioningOperations.classifyDaemonHost(
                    host: daemonHost, controller: state.controller)
                : .notApplicable
            // 6b. The RENDERED controller script vs the deployed template. A
            //     read, not a repair: `status`/`plan`/`ensure` are the flows
            //     that must not silently write, so they report the finding and
            //     name the re-render command (§1 field report, 2026-08-20).
            state.controllerScript = await operations.observeControllerScript(
                site: profile, configuration: configuration)
        }

        // 7. The local forward — checked against where the controller runs
        //    NOW. Only a CURRENT daemon-host record can indict the forward's
        //    target; a stale record is not evidence of the new node.
        let persistedPort = Self.persistedPort(for: site)
        let currentDaemonHost: String?
        if case .current(let host) = state.daemonHost {
            currentDaemonHost = host
        } else {
            currentDaemonHost = nil
        }
        state.tunnel = await tunnel.observe(
            site: profile, persistedPort: persistedPort,
            targetHost: currentDaemonHost)

        // 8/9/10. The endpoint, the token, and the saved registration.
        let token = secrets.token(forKey: site.tokenKey)
        state.bearerToken = token == nil ? .absent : .present
        if let baseURL = Self.baseURL(for: site, tunnel: state.tunnel) {
            let probe = await endpoint.probe(baseURL: baseURL, token: token)
            // The layer, by the one sorting of a probe.
            state.serverHTTP = probe.serverHTTP(noAnswer: "the endpoint did not answer")
            if probe.reachable {
                state.deployedControllerBuild = probe.deployedBuild
                if token != nil { state.bearerToken = .accepted }
            } else if probe.authFailed, token != nil, probe.failureClass == .tokenRefused {
                // A refusal, HTTP 401 or 403, is a server that answered. Only
                // a 401 is about the token (`ClusterEndpointProbeFailure`),
                // so only a 401 makes a token that was shown a rejected one.
                // Behind a 403 a stored token stays `present`, and none
                // stays `absent`: nothing has said anything about the token.
                state.bearerToken = .rejected
            }
        } else {
            state.serverHTTP = .unreachable(reason: "no endpoint to probe yet")
        }

        if registrationDuplicates > 1 {
            state.registration = .duplicate(count: registrationDuplicates)
        } else if let endpointString = site.lastEndpoint,
            Self.registrationMatches(site: site, tunnel: state.tunnel)
        {
            state.registration = .present(endpoint: endpointString)
        } else {
            state.registration = .absent
        }
        // The count is of the recorded job and the ones before it, so it is
        // taken only where the list begins with that job.
        let controllers = recordedControllers ?? recordedController.map { [$0] } ?? []
        if controllers.first?.jobID == recordedController?.jobID {
            var servingNow = false
            if case .reachable = state.serverHTTP { servingNow = true }
            state.controllersNotSeenServingInARow =
                ClusterProvisioningOperations.controllersNotSeenServingInARow(
                    controllers, newest: state.controller, servingNow: servingNow)
        }
        return state
    }

    // MARK: Derivations

    /// The env file the validate/controller steps source.
    public static func envFile(
        for configuration: ClusterProvisioningConfiguration
    ) -> String {
        let trimmed = configuration.bootstrapEnvFile
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty
            ? ClusterProvisioningConfiguration.defaultEnvFile : trimmed
    }

    /// The local port the registry remembers for this site, if any.
    static func persistedPort(for site: ClusterSiteRecord) -> Int? {
        guard let endpoint = site.lastEndpoint,
            let url = ClusterConnectionStore.endpointURL(from: endpoint)
        else { return site.profile.isSSHTransport ? site.profile.preferredLocalPort : nil }
        return url.port
    }

    /// Where HTTP should go right now: the direct URL, or the live forward's
    /// local label. Nil when there is nothing to talk to.
    static func baseURL(
        for site: ClusterSiteRecord, tunnel: ClusterTunnelObservation
    ) -> URL? {
        if let direct = site.profile.directURLString {
            return ClusterConnectionStore.endpointURL(from: direct)
        }
        guard case .up(let localPort) = tunnel else { return nil }
        return ClusterSiteProfile.localhostBaseURL(port: localPort)
    }

    /// A registration is only PRESENT when the recorded endpoint is the one
    /// the live forward actually uses — a remembered port that moved is a
    /// registration to update, not one to trust.
    static func registrationMatches(
        site: ClusterSiteRecord, tunnel: ClusterTunnelObservation
    ) -> Bool {
        guard site.profile.isSSHTransport else { return site.lastEndpoint != nil }
        guard case .up(let localPort) = tunnel, let endpoint = site.lastEndpoint,
            let url = ClusterConnectionStore.endpointURL(from: endpoint)
        else { return false }
        return url.port == localPort
    }
}
