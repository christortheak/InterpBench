import ExperimentKit
import SwiftUI

/// WS3 Cluster Health card (Home dashboard): one glanceable section that
/// makes "you never need to ssh in" checkable — connection, storage bars,
/// purge risk, HF cache, next maintenance window, evidence pending, and the
/// housekeeping scan's freshness. Rendering only: every threshold, verdict,
/// and countdown comes from ExperimentKit (`StorageSeverity`,
/// `HousekeepingPurgeRisk.isCritical`, `MaintenanceWindow.countdown…`,
/// `EvidenceAutoImportService`), where it is unit-tested.
struct ClusterHealthCard: View {
    @Bindable var service: ChatService

    @State private var model = ClusterHealthModel()
    @State private var showingMaintenanceEditor = false

    private var cluster: ClusterConnectionStore { service.cluster }

    var body: some View {
        Section("Cluster health — \(cluster.substrateLabel)") {
            connectionRow
            if let failure = cluster.tokenSaveFailure {
                // The connection is as the row above says. What failed is
                // keeping the token, which no other row would show.
                Text(failure).font(.caption).foregroundStyle(.orange).textSelection(.enabled)
            }
            if let capabilities = cluster.capabilities {
                LabeledContent("Running controller", value: capabilities.runningEngineVersion ?? "Build not reported")
                    .font(.caption).textSelection(.enabled)
                LabeledContent("Deployed code", value: capabilities.deployedBuildCommit ?? "Build not reported")
                    .font(.caption).textSelection(.enabled)
                if let advisory = ClusterServerBuildReport(running: capabilities.runningEngineVersion, deployed: capabilities.deployedBuildCommit).advisory {
                    Text(advisory).font(.caption).foregroundStyle(.orange).textSelection(.enabled)
                }
                Button("Refresh connection details") { Task { _ = await cluster.connect() } }
                    .disabled(cluster.isConnecting)
            }
            if cluster.capabilities == nil {
                Text("connect to see housekeeping (toolbar connection dot)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else if cluster.capabilities?.supportsHousekeeping != true {
                // Capability-gated graceful degradation (WS6.4): one quiet
                // line, not a mystery failure.
                Text("server predates housekeeping — update steerlab-server for "
                    + "quota, purge, and maintenance visibility")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                housekeepingRows
            }
        }
        .task(id: healthTaskKey) {
            // Auto-import needs only the jobs API — register it even when
            // the server predates housekeeping (idempotent).
            cluster.registerEvidenceAutoImport()
            await model.refresh(cluster: cluster)
        }
        .sheet(isPresented: $showingMaintenanceEditor) {
            MaintenanceWindowsEditor(
                cluster: cluster,
                initialWindows: model.status?.maintenance?.windowList ?? [],
                onSaved: { canonical in
                    model.noteMaintenanceWindows(canonical)
                })
        }
    }

    /// Re-fetch when the workspace/connection identity changes.
    private var healthTaskKey: String {
        let connected = cluster.capabilities != nil
        let origin = cluster.evidenceImportOrigin
        return "\(origin?.serverIdentity ?? "local")|\(origin?.remoteRoot ?? "unknown")|\(origin?.workspaceRoot.path ?? "")|\(connected)|\(cluster.capabilities?.supportsHousekeeping == true)"
    }

    // MARK: Connection

    @ViewBuilder
    private var connectionRow: some View {
        let line = connectionLine
        LabeledContent("Connection") {
            Label(line.text, systemImage: line.symbol)
                .font(.caption)
                .foregroundStyle(line.color)
                .textSelection(.enabled)
                .help(line.help)
        }
    }

    /// The connection's own state, never the shared `status` sentence.
    ///
    /// UI audit 2026-09-06 (headline 6): substring-matching `status` painted
    /// this row red on "install failed: …" and amber on "requesting install
    /// of …" while the connection was fine, and left it green on "workspace
    /// switch refused". SSH sites read their tunnel; direct sites read
    /// `ClusterConnectionStore.connectionPhase` (in-flight flag, capabilities,
    /// last connect failure). The status sentence is still shown — as the
    /// row's hover text, where it cannot masquerade as connection state.
    private var connectionLine: (text: String, color: Color, symbol: String, help: String) {
        let statusSentence = cluster.status ?? "no status reported"
        if cluster.activeSite?.isSSHTransport == true,
            let state = cluster.attachedTunnel?.state
        {
            switch state {
            case .up:
                return (state.displayDescription, .green, "circle.fill", statusSentence)
            case .needsAuth, .opening:
                return (state.displayDescription, .orange, "circle.fill", statusSentence)
            case .degraded:
                return (
                    state.displayDescription, .red, "exclamationmark.triangle.fill",
                    statusSentence
                )
            case .idle, .closed:
                return (state.displayDescription, .secondary, "circle", statusSentence)
            }
        }
        switch cluster.connectionPhase {
        case .connected:
            return ("connected", .green, "circle.fill", statusSentence)
        case .connecting:
            return ("connecting…", .orange, "circle.fill", statusSentence)
        case .failed(let reason):
            return (
                "not connected — \(reason)", .red, "exclamationmark.triangle.fill",
                statusSentence
            )
        case .idle:
            return (
                cluster.activeWorkspace == .local ? "local (no server)" : "not connected",
                .secondary, "circle", statusSentence
            )
        }
    }

    // MARK: Housekeeping rows

    @ViewBuilder
    private var housekeepingRows: some View {
        if let error = model.errorLine {
            Label(error, systemImage: "exclamationmark.triangle")
                .font(.caption)
                .foregroundStyle(.orange)
                .textSelection(.enabled)
        }
        if let status = model.status {
            storageRows(status)
            purgeRow(status)
            cacheRow(status)
            throughputRows(status)
            maintenanceRow(status)
            evidenceRows(status)
            freshnessRow(status)
        } else if model.isLoading {
            HStack(spacing: 6) {
                ProgressView().controlSize(.mini)
                Text("fetching housekeeping status…")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    // MARK: Storage

    @ViewBuilder
    private func storageRows(_ status: RemoteHousekeepingStatus) -> some View {
        let roles = status.rootMap.keys.sorted()
        ForEach(roles, id: \.self) { role in
            if let root = status.rootMap[role] {
                storageRow(role: role, root: root)
            }
        }
        // df-level numbers cover the WHOLE shared filesystem; on a cluster
        // your quota is far smaller and bites first. Say so instead of
        // letting a 2 PB bar imply headroom — and, since WP5 Step 11, show
        // the site's own quota command's output when it declared one. The
        // engine never parses that text, so neither does this view: it is
        // displayed verbatim beside the bars it corrects (audit c46).
        if status.rootMap.values.contains(where: { $0.scope == "filesystem" }) {
            Text(
                status.quota?.hasContent == true
                    ? "Bars show whole-filesystem usage. Your allocation's quota, "
                        + "from this site's own command, is below."
                    : "Bars show whole-filesystem usage, not your allocation's quota."
            )
            .font(.caption2)
            .foregroundStyle(.secondary)
        }
        if let quota = status.quota, quota.hasContent {
            quotaRow(quota)
        }
    }

    @ViewBuilder
    private func quotaRow(_ quota: HousekeepingQuota) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            if let output = quota.output, !output.isEmpty {
                Text(output)
                    .font(.caption2.monospaced())
                    .textSelection(.enabled)
            }
            if let error = quota.error, !error.isEmpty {
                Text(error)
                    .font(.caption2)
                    .foregroundStyle(.orange)
            }
        }
        .help(quota.command.map { "site quota command: \($0)" } ?? "site quota command")
    }

    @ViewBuilder
    private func storageRow(role: String, root: HousekeepingRoot) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 8) {
                Text(Self.storageRoleLabel(role))
                    .font(.caption.weight(.medium))
                Spacer()
                Text(storageSummary(root))
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
            }
            ProgressView(value: min(max(root.usedFraction ?? 0, 0), 1))
                .tint(severityColor(root.severity))
                .controlSize(.small)
            if let warning = root.warning, !warning.isEmpty {
                // The server's own words, verbatim.
                Text(warning)
                    .font(.caption2)
                    .foregroundStyle(.orange)
                    .textSelection(.enabled)
            }
        }
        .help("\(role) root\(root.path.map { " — \($0)" } ?? "")")
    }

    /// The scan reports storage ROLES by their manifest key; the row reads
    /// better with the role's plain name (the key stays in the tooltip, since
    /// it is what the site profile and the server speak).
    private static func storageRoleLabel(_ role: String) -> String {
        switch role {
        case "workspace": "Workspace"
        case "hfCache": "Model cache"
        case "metadata": "Metadata"
        case "archive": "Archive"
        default: role
        }
    }

    private func storageSummary(_ root: HousekeepingRoot) -> String {
        let used = HousekeepingFormat.gigabytes(root.usedBytes)
        let total = HousekeepingFormat.gigabytes(root.totalBytes)
        if let fraction = root.usedFraction {
            return "\(used) / \(total) (\(Int((fraction * 100).rounded()))%)"
        }
        return "\(used) / \(total)"
    }

    private func severityColor(_ severity: StorageSeverity) -> Color {
        switch severity {
        case .ok: .green
        case .amber: .orange
        case .red: .red
        }
    }

    // MARK: Purge risk

    @ViewBuilder
    private func purgeRow(_ status: RemoteHousekeepingStatus) -> some View {
        if let risk = status.purgeRisk {
            let critical = risk.isCritical
            LabeledContent("Purge risk") {
                Text(purgeSummary(risk))
                    .font(.caption)
                    .foregroundStyle(critical ? Color.red : ((risk.fileCount ?? 0) > 0 ? .orange : .secondary))
            }
            .help(purgeHelp(risk))
        } else {
            LabeledContent("Purge risk") {
                Text("not scanned")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func purgeSummary(_ risk: HousekeepingPurgeRisk) -> String {
        let count = risk.fileCount ?? 0
        guard count > 0 else { return "none" }
        var line = "\(count) file\(count == 1 ? "" : "s"), "
            + HousekeepingFormat.gigabytes(risk.totalBytes)
        if let worst = risk.worstOffenders.compactMap(\.ageDays).max() {
            line += ", oldest \(Int(worst))d"
        }
        if let threshold = risk.thresholdDays {
            // A purge window is one institution's policy. When the server says
            // it fell back to its own default, say so rather than presenting
            // a stranger's number as this site's (WP5 Step 11).
            line += risk.usesDefaultPolicy
                ? " (assumed purge at \(threshold)d — site policy undeclared)"
                : " (purge at \(threshold)d)"
        }
        return line
    }

    private func purgeHelp(_ risk: HousekeepingPurgeRisk) -> String {
        guard !risk.worstOffenders.isEmpty else {
            return "files whose access age approaches the site's purge window"
        }
        return risk.worstOffenders.prefix(5)
            .map { "\($0.path ?? "?") — \(Int($0.ageDays ?? 0))d, \(HousekeepingFormat.gigabytes($0.bytes))" }
            .joined(separator: "\n")
    }

    // MARK: HF cache

    @ViewBuilder
    private func cacheRow(_ status: RemoteHousekeepingStatus) -> some View {
        if let cache = status.hfCache {
            LabeledContent("HF cache") {
                Text("\(cache.modelList.count) model\(cache.modelList.count == 1 ? "" : "s"), "
                    + HousekeepingFormat.gigabytes(cache.totalBytes))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .help(cache.root ?? "server model cache")
        }
    }

    // MARK: Throughput

    /// The server folds each finished job into a global rate AND a
    /// per-instrument-family rate for the same (model, GPU) (2026-08-20), so
    /// several rows per pair are expected — each is labeled with its scope
    /// (`familyLabel`; "all families" is the global row) rather than looking
    /// like duplicates. Absent section (older server, nothing observed yet)
    /// renders nothing.
    @ViewBuilder
    private func throughputRows(_ status: RemoteHousekeepingStatus) -> some View {
        let entries = status.throughput?.entryList ?? []
        if !entries.isEmpty {
            VStack(alignment: .leading, spacing: 2) {
                Text("Throughput")
                    .font(.caption.weight(.medium))
                ForEach(Array(entries.enumerated()), id: \.offset) { _, entry in
                    Text(throughputSummary(entry))
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
            }
            .help("observed records/hour per (model, GPU) — the walltime "
                + "estimator's feed; one pair lists a row per instrument "
                + "family plus the all-families average, and a token-bounded "
                + "rate is quoted at its recorded token basis")
        }
    }

    private func throughputSummary(_ entry: HousekeepingThroughputEntry) -> String {
        var rate = entry.recordsPerHour.map { "\(Int($0.rounded()))/h" } ?? "?/h"
        // A token-bounded rate is normalized to its entry's basis server-side,
        // so "600/h" alone misreads by whatever ratio the next submission's
        // maxTokens differs; say the budget the number is quoted at.
        if let basis = entry.tokensBasis {
            rate += " @ \(Int(basis.rounded())) tok"
        }
        var line = "\(entry.modelID ?? "?") · \(entry.gpuType ?? "?") — \(rate) · \(entry.familyLabel)"
        if let samples = entry.samples {
            line += " (n=\(samples))"
        }
        return line
    }

    // MARK: Maintenance

    @ViewBuilder
    private func maintenanceRow(_ status: RemoteHousekeepingStatus) -> some View {
        HStack(alignment: .firstTextBaseline) {
            LabeledContent("Maintenance") {
                Text(maintenanceSummary(status.maintenance))
                    .font(.caption)
                    .foregroundStyle(status.maintenance?.next == nil ? .secondary : .primary)
            }
            Button("Edit Windows…") { showingMaintenanceEditor = true }
                .controlSize(.mini)
                .help("edit the server's maintenance windows — submissions that "
                    + "would cross a window are refused by the executor")
        }
        if status.maintenance?.stale == true {
            Text("maintenance calendar is stale — confirm the windows against the "
                + "site's announcements")
                .font(.caption2)
                .foregroundStyle(.orange)
        }
    }

    private func maintenanceSummary(_ maintenance: HousekeepingMaintenance?) -> String {
        guard let maintenance else { return "no calendar" }
        guard let next = maintenance.next else {
            let count = maintenance.windowList.count
            return count == 0 ? "no windows declared" : "no upcoming window (\(count) past)"
        }
        var line = next.label?.isEmpty == false ? next.label ?? "" : "next window"
        if let countdown = next.countdownDescription() {
            line += " — \(countdown)"
        }
        if let start = next.startDate {
            line += " (\(start.formatted(date: .abbreviated, time: .shortened)))"
        }
        return line
    }

    // MARK: Evidence

    /// One line for the archives the server keeps and does not offer.
    static func withheldLine(_ withheld: [HousekeepingEvidenceBundle]) -> String {
        let runs = Array(Set(withheld.compactMap(\.runId))).sorted()
        var line = "\(withheld.count) archive\(withheld.count == 1 ? "" : "s") "
            + "on the server \(withheld.count == 1 ? "is" : "are") not offered: "
            + "the evidence of \(runs.isEmpty ? "the run" : runs.joined(separator: ", ")) "
            + "is not ready."
        if let reason = withheld.compactMap(\.reason).first(where: { !$0.isEmpty }) {
            line += " \(reason)"
            if !line.hasSuffix(".") { line += "." }
        }
        return line + " The run's job says what repairs it; nothing is imported until then."
    }

    @ViewBuilder
    private func evidenceRows(_ status: RemoteHousekeepingStatus) -> some View {
        let importer = cluster.evidenceAutoImport
        let origin = model.origin
        let withheld = status.evidence?.withheldList ?? []
        let pending = origin.flatMap { origin in
            importer?.pendingCandidates(
                fromHousekeepingBundles: status.evidence?.bundleList ?? [],
                withheld: withheld, origin: origin)
        } ?? []
        HStack(alignment: .firstTextBaseline) {
            LabeledContent("Evidence pending") {
                Text(pending.isEmpty
                    ? "no pending bundles in this listing"
                    : "\(pending.count) bundle\(pending.count == 1 ? "" : "s") on the server")
                    .font(.caption)
                    .foregroundStyle(pending.isEmpty ? Color.secondary : Color.orange)
            }
            if !pending.isEmpty {
                Button(importer?.isImporting == true ? "Importing…" : "Import now") {
                    guard let origin else { return }
                    Task {
                        let importer = cluster.registerEvidenceAutoImport()
                        await importer.importNow(candidates: pending, origin: origin)
                        await model.refresh(cluster: cluster, force: false)
                    }
                }
                .controlSize(.mini)
                .disabled(importer?.isImporting == true || origin != cluster.evidenceImportOrigin)
                .help(
                    origin != cluster.evidenceImportOrigin
                        ? "this listing was fetched for a different workspace "
                            + "or site — refresh before importing, so the "
                            + "bundles land under the workspace they belong to"
                        : "download each bundle, verify its hash manifest, and "
                            + "land it under this workspace's runs/")
            }
        }
        if !withheld.isEmpty {
            // Archives of runs whose evidence is not ready: kept on the
            // server, never offered. The run's job says why and what
            // repairs it.
            Text(Self.withheldLine(withheld))
                .font(.caption2)
                .foregroundStyle(.orange)
                .textSelection(.enabled)
        }
        if let entry = cluster.activeServer {
            Toggle(
                "Auto-import evidence from this site",
                isOn: Binding(
                    get: { cluster.autoImportEnabled(for: entry) },
                    set: { cluster.setAutoImportEnabled($0, for: entry) }))
                .font(.caption)
                .controlSize(.mini)
                .help("when on, succeeded run jobs' evidence bundles are "
                    + "hash-verified and imported into this workspace "
                    + "automatically (default: on for SSH sites, off for "
                    + "direct/localhost servers)")
        }
        if let summary = importer?.lastSummary {
            Text(summary)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
        }
        if let importer, !importer.failures.isEmpty {
            ForEach(importer.failures.keys.filter { $0.origin == origin }
                .sorted { $0.bundlePath < $1.bundlePath }, id: \.self) { key in
                if let failure = importer.failures[key] {
                    Label(
                        "import failed (\(failure.attempts)×"
                            + (failure.exhausted ? ", retries exhausted" : "")
                            + "): \(URL(filePath: key.bundlePath).lastPathComponent) — \(failure.message)",
                        systemImage: "exclamationmark.triangle")
                        .font(.caption2)
                        .foregroundStyle(.red)
                        .textSelection(.enabled)
                        .lineLimit(3)
                }
            }
        }
    }

    // MARK: Freshness

    @ViewBuilder
    private func freshnessRow(_ status: RemoteHousekeepingStatus) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            LabeledContent("Scanned") {
                Text(freshnessText(status))
                    .font(.caption2)
                    .foregroundStyle(status.isStale() ? .orange : .secondary)
            }
            Button(model.isForcing ? "Refreshing…" : "Refresh") {
                Task { await model.forceRefresh(cluster: cluster) }
            }
            .controlSize(.mini)
            .disabled(model.isForcing || !hasToken)
            .help(hasToken
                ? "force a server-side rescan (privileged route)"
                : "forcing a rescan is a privileged route — save a bearer token "
                    + "for this server first")
        }
    }

    private func freshnessText(_ status: RemoteHousekeepingStatus) -> String {
        guard let date = status.generatedDate else { return "unknown" }
        let text = date.formatted(.relative(presentation: .named))
        return status.isStale() ? "\(text) — stale (tick not running?)" : text
    }

    private var hasToken: Bool {
        if !cluster.token.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return true
        }
        guard let entry = cluster.activeServer else { return false }
        return cluster.storedToken(for: entry)?.isEmpty == false
    }
}

/// Fetch-and-hold state for the health card. Interpretation stays in
/// ExperimentKit; this only talks to the client and stores the answer.
@Observable @MainActor
final class ClusterHealthModel {
    private(set) var status: RemoteHousekeepingStatus?
    private(set) var origin: EvidenceImportOrigin?
    private(set) var errorLine: String?
    private(set) var isLoading = false
    private(set) var isForcing = false

    func refresh(cluster: ClusterConnectionStore, force: Bool = false) async {
        guard cluster.capabilities?.supportsHousekeeping == true,
            let client = cluster.client, let capturedOrigin = cluster.evidenceImportOrigin
        else {
            origin = nil
            status = nil
            return
        }
        // Make sure the auto-import service exists so pending/imported state
        // renders (registration is idempotent and workspace-scoped).
        cluster.registerEvidenceAutoImport()
        isLoading = true
        defer { isLoading = false }
        do {
            let fetched = try await client.housekeepingStatus()
            guard cluster.evidenceImportOrigin == capturedOrigin else { return }
            origin = capturedOrigin
            status = fetched
            errorLine = nil
        } catch {
            guard cluster.evidenceImportOrigin == capturedOrigin else { return }
            errorLine = "could not fetch housekeeping status: \(error.localizedDescription)"
        }
    }

    func forceRefresh(cluster: ClusterConnectionStore) async {
        guard let client = cluster.client, let capturedOrigin = cluster.evidenceImportOrigin else { return }
        isForcing = true
        defer { isForcing = false }
        do {
            if let refreshed = try await client.refreshHousekeeping() {
                guard cluster.evidenceImportOrigin == capturedOrigin else { return }
                origin = capturedOrigin
                status = refreshed
                errorLine = nil
            } else {
                guard cluster.evidenceImportOrigin == capturedOrigin else { return }
                await refresh(cluster: cluster)
            }
        } catch {
            guard cluster.evidenceImportOrigin == capturedOrigin else { return }
            // Privileged route — auth refusals surface verbatim.
            errorLine = "refresh refused: \(error.localizedDescription)"
        }
    }

    /// The editor saved — reflect the server's canonical list immediately.
    func noteMaintenanceWindows(_ windows: [MaintenanceWindow]) {
        guard var current = status else { return }
        var maintenance = current.maintenance ?? HousekeepingMaintenance()
        maintenance.windows = windows
        maintenance.next = windows
            .filter { ($0.endDate ?? .distantPast) > Date() }
            .sorted { ($0.startDate ?? .distantFuture) < ($1.startDate ?? .distantFuture) }
            .first
        current.maintenance = maintenance
        status = current
    }
}
