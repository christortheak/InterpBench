import ExperimentKit
import SwiftUI

// =============================================================================
// WP3 — the Local Engine sheet: "bootstrap, but localhost", as the researcher
// sees it.
//
// The rules this view obeys, and why:
//
//   * TEXT, NOT CHROME. Every step renders its precondition and what it
//     decided, in sentences. A row that says "skipped" is useless; a row that
//     says "skipped — Server/.venv.nosync already exists and matches
//     requirements-macos-arm64.lock" is a report.
//   * NOTHING DOWNLOADS BEFORE IT IS NAMED. The download preamble sits above
//     the button that starts the work, not in a log the researcher reads
//     afterwards.
//   * macOS 27 LAYOUT RULE (see MEMORY: split-view minimum crash). This is a
//     plain sheet — no split view, no NavigationSplitView, no column minimum
//     that changes mid-cycle. The one variable-height region (the step list
//     plus the qualification rows) lives inside a ScrollView with a FIXED
//     frame, so the sheet's own height never moves as the flow progresses.
// =============================================================================

struct LocalEngineSetupSheet: View {
    @Bindable var engine: LocalEngineProvisioner
    let service: ChatService
    /// The running server's lifecycle owner — Restart terminates through its
    /// identity-gated stop, never a bare kill.
    let server: LocalServerController

    @Environment(\.dismiss) private var dismiss

    /// The engine's live model registry (`GET /api/state` on loopback),
    /// polled while the sheet is open; nil while the engine is not
    /// answering, which hides the controls section entirely.
    @State private var engineState: RemoteState?
    @State private var engineCapabilities: ClusterCapabilities?
    /// Outcome sentence of the last engine control action.
    @State private var engineControlNote: String?
    @State private var engineActionInFlight = false
    @State private var confirmingRestart = false
    @State private var restarting = false
    @State private var stopping = false
    /// The Reinstall Packages confirmation — the moment the download size is
    /// in front of the researcher as they commit to it.
    @State private var confirmingSync = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if engineState != nil { engineControlsSection }
                    if !engine.downloadPreamble.isEmpty { downloadNotice }
                    if !engine.environmentSyncPreamble.isEmpty { syncNotice }
                    stepList
                    if let report = engine.qualification {
                        qualificationSection(report)
                    }
                    if let skew = engine.skewAdvisory { skewNotice(skew) }
                }
                .padding(.vertical, 2)
            }
            // Fixed, not content-derived: the list grows by many rows as the
            // flow runs, and a sheet that resizes under the pointer is the
            // exact shape macOS 27 punishes.
            .frame(height: 380)
            Divider()
            controls
        }
        .padding(18)
        .frame(width: 620)
        .task { if engine.phase == .unknown { await engine.refreshPlan() } }
        .task { await pollEngine() }
        .confirmationDialog(
            "Restart the local engine?",
            isPresented: $confirmingRestart,
            titleVisibility: .visible
        ) {
            Button("Stop and restart", role: .destructive) {
                Task { await restartEngine() }
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text(
                "Terminates the engine process (unloading every resident "
                    + "model and aborting any in-flight load or generation), "
                    + "then provisions and starts it again. Nothing installed "
                    + "is re-downloaded.")
        }
    }

    // MARK: Header

    private var header: some View {
        VStack(alignment: .leading, spacing: 4) {
            // Named the way the compute choices name it, so a researcher who
            // picked "This Mac, full capabilities" recognises where they are.
            Text("\(ComputeChoice.macFullCapabilities.title): the Python engine on this Mac")
                .font(.headline)
            Text(engine.statusLine)
                .font(.subheadline)
                .foregroundStyle(statusColor)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
            // The engine process's own sentence, whole. The connection menu
            // shows it short, and this is where the rest of it is read.
            Text("Engine process: " + server.statusLine)
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
            Text(
                "This sets up the Python engine on this Mac, which runs every "
                    + "method. Each step checks what is already there before "
                    + "it does anything, so stopping and running it again "
                    + "continues rather than starting over. Nothing is "
                    + "downloaded here until you press Set Up, or confirm "
                    + "Reinstall Packages when it is offered. The one download "
                    + "SteerLab starts itself is the one an update's "
                    + "confirmation states: the packages a new version "
                    + "changed, when it first opens.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var statusColor: Color {
        switch engine.phase {
        case .failed: return .red
        case .cancelled: return .orange
        case .ready: return .green
        default: return .primary
        }
    }

    // MARK: Engine controls (field incident 2026-08-29)

    // The pane used to be report-only: when a silent 55 GB download held
    // the engine's only resident-model slot, nothing here could unload,
    // cancel, or restart — the researcher SIGTERMed the process by hand.
    // These controls are the pane-side repair; each speaks the engine's
    // typed routes and reports the engine's own answer.

    private var engineClient: ClusterClient? {
        guard let url = URL(string: "http://127.0.0.1:\(engine.port)") else {
            return nil
        }
        return ClusterClient(profile: ClusterConnectionProfile(baseURL: url))
    }

    private var engineControlsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Running engine — resident models")
                .font(.subheadline.weight(.semibold))
            let loaded = engineState?.loadedModels ?? []
            if loaded.isEmpty {
                Text("no models resident — the slot is free")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            ForEach(loaded) { model in
                VStack(alignment: .leading, spacing: 1) {
                    HStack(spacing: 6) {
                        Text(model.modelID)
                            .font(.caption.weight(.medium))
                        Text(residencyLabel(model))
                            .font(.caption2)
                            .foregroundStyle(
                                model.loading == true ? .orange : .secondary)
                    }
                    // The load's live phase — download progress included —
                    // for the researcher who missed the load stream.
                    if model.loading == true, let phase = model.loadPhase {
                        Text(phase)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            HStack(spacing: 8) {
                Button("Unload Models") { Task { await unloadModels() } }
                    .disabled(
                        engineActionInFlight
                            || !loaded.contains { $0.loading != true })
                    .help(
                        "release every idle resident model slot "
                            + "(POST /api/models/unload) — a model mid-"
                            + "generation or mid-load is never touched")
                if loaded.contains(where: { $0.loading == true }),
                    engineCapabilities?.supportsLoadCancel == true
                {
                    Button("Cancel Load") { Task { await cancelEngineLoad() } }
                        .disabled(engineActionInFlight)
                        .help(
                            "interrupt the load in flight and free its slot "
                                + "(POST /api/models/load/cancel) — a download "
                                + "stops within seconds, a weight copy at its "
                                + "next phase boundary")
                }
                Button(restarting ? "Restarting…" : "Restart Engine…") {
                    confirmingRestart = true
                }
                .disabled(restarting || stopping || engine.isBusy)
                .help(
                    "terminate the engine process and provision + start it "
                        + "again — the recovery of last resort when a slot "
                        + "is wedged")
                // The sheet that starts the engine also stops it: a field
                // report found a running engine and no way to end it.
                Button(stopping ? "Stopping…" : "Stop Engine") {
                    Task { await stopEngine() }
                }
                .disabled(restarting || stopping || engine.isBusy)
                .help(
                    "ends the engine process on this Mac — every resident "
                        + "model is unloaded and anything it was computing "
                        + "is lost; files already in the workspace stay. "
                        + "Set Up starts it again")
                Spacer()
            }
            if let note = engineControlNote {
                Text(note)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
        }
        .padding(10)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
    }

    private func residencyLabel(_ model: RemoteLoadedModel) -> String {
        if model.loading == true {
            return model.cancelRequested == true
                ? "loading — cancel requested" : "loading…"
        }
        var parts: [String] = []
        if let device = model.device { parts.append(device) }
        if let dtype = model.dtype { parts.append(dtype) }
        let where_ = parts.isEmpty ? "" : " (\(parts.joined(separator: ", ")))"
        return (model.busy == true ? "busy" : "resident") + where_
    }

    private func pollEngine() async {
        while !Task.isCancelled {
            await refreshEngine()
            try? await Task.sleep(for: .seconds(2))
        }
    }

    private func refreshEngine() async {
        guard let client = engineClient else { return }
        if engineCapabilities == nil {
            engineCapabilities = try? await client.capabilities()
        }
        engineState = try? await client.state()
    }

    private func unloadModels() async {
        guard let client = engineClient else { return }
        engineActionInFlight = true
        defer { engineActionInFlight = false }
        do {
            let result = try await client.unloadModels()
            // The engine's own hint wins: "unloaded: 0" alone is the dead
            // end the incident hit — the hint names the cancel verb.
            engineControlNote = result.hint
                ?? "released \(result.unloaded) resident model "
                + "slot\(result.unloaded == 1 ? "" : "s")"
        } catch {
            engineControlNote = "unload failed: " + Self.describe(error)
        }
        await refreshEngine()
    }

    /// The engine's own words, never the Swift debug form: `\(error)` on a
    /// `ClientError.badResponse` printed the raw JSON body (UI audit
    /// 2026-09-06). `ServerJobsPanelView` already unwraps the same way.
    private static func describe(_ error: any Error) -> String {
        if let client = error as? ClusterClient.ClientError {
            return ClusterClient.unwrappingDetail(client).description
        }
        return error.localizedDescription
    }

    private func cancelEngineLoad() async {
        guard let client = engineClient else { return }
        engineActionInFlight = true
        defer { engineActionInFlight = false }
        do {
            let result = try await client.cancelModelLoad()
            engineControlNote = result.note
                ?? "cancel requested for \(result.cancelRequested.count) load(s)"
        } catch {
            engineControlNote = "cancel failed: " + Self.describe(error)
        }
        await refreshEngine()
    }

    private func restartEngine() async {
        restarting = true
        defer { restarting = false }
        guard await stopRunningEngine() else { return }
        engineState = nil
        engineControlNote = "engine stopped — starting it again"
        engine.run(host: service)
    }

    private func stopEngine() async {
        stopping = true
        defer { stopping = false }
        guard await stopRunningEngine() else { return }
        engineState = nil
        engineControlNote = nil
        // The steps above still read as they did while it ran: look again,
        // so the sheet says the engine is not running and offers Set Up.
        await engine.refreshPlan()
    }

    /// Ends the engine process and answers whether it is gone. On a failure
    /// the reason is left in `engineControlNote`.
    private func stopRunningEngine() async -> Bool {
        // The provisioner does not retain the server process; the
        // controller's identity-gated stop is the one safe terminate. An
        // engine started AFTER app launch is adopted from its pidfile first.
        server.adoptIfRunning()
        // Nothing this app may stop, and an engine still answers: say so at
        // once. Waiting out the loop below for a stop that was never sent
        // read as a stop that hung.
        if server.phase == .idle,
            LocalServerPidfile.endpointIsSteerLab(port: engine.port)
        {
            engineControlNote = "an engine answers on port \(engine.port), and "
                + "it is not one this app can stop (\(server.statusLine)) — "
                + "stop it from the terminal that started it, then Re-verify"
            return false
        }
        server.stop()
        for _ in 0 ..< 240 {
            if server.phase == .idle,
                !LocalServerPidfile.endpointIsSteerLab(port: engine.port)
            {
                break
            }
            try? await Task.sleep(for: .milliseconds(50))
        }
        if LocalServerPidfile.endpointIsSteerLab(port: engine.port) {
            engineControlNote = "the engine did not stop "
                + "(\(server.statusLine)) — stop it from the terminal that "
                + "started it, then Re-verify"
            return false
        }
        return true
    }

    // MARK: Downloads

    private var downloadNotice: some View {
        VStack(alignment: .leading, spacing: 4) {
            Label("This will download", systemImage: "arrow.down.circle")
                .font(.subheadline.weight(.semibold))
            ForEach(Array(engine.downloadPreamble.enumerated()), id: \.offset) { _, line in
                Text("• " + line)
                    .font(.caption)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Text(
                "uv and CPython come from pinned, sha256-verified artifacts; the "
                    + "wheels come from PyPI as pinned by the committed "
                    + "platform lock. Nothing is fetched until you press Set Up.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(10)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
    }

    /// Reinstall Packages is offered, never part of Set Up, so its download is
    /// stated here on its own rather than folded into the plan's preamble.
    private var syncNotice: some View {
        VStack(alignment: .leading, spacing: 4) {
            Label(
                "The installed packages do not match this engine's lock",
                systemImage: "shippingbox")
                .font(.subheadline.weight(.semibold))
            Text("Reinstall Packages would download:")
                .font(.caption)
            ForEach(Array(engine.environmentSyncPreamble.enumerated()), id: \.offset) { _, line in
                Text("• " + line)
                    .font(.caption)
                    .fixedSize(horizontal: false, vertical: true)
            }
            // The promise holds only until it starts.
            Text(
                Self.syncExplanation
                    + (engine.offeredActionInFlight == "Reinstall Packages"
                        ? "" : " Nothing is fetched until you choose "
                            + "Reinstall Packages and confirm."))
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(10)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
    }

    private static let syncExplanation =
        "Only packages that changed are fetched, and any already downloaded are "
            + "reused, so the figure is a ceiling. Anything the lock does not list, "
            + "including packages you added yourself, is removed. Once started, it "
            + "runs to the end."

    // MARK: Steps

    private var stepList: some View {
        VStack(alignment: .leading, spacing: 10) {
            ForEach(engine.plan) { entry in
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Image(systemName: icon(for: entry))
                        .foregroundStyle(color(for: entry))
                        .frame(width: 16)
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text(entry.step.title)
                                .font(.subheadline.weight(.semibold))
                            if let note = engine.progress[entry.step] {
                                Text(note)
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Text("Checks: " + entry.step.precondition)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                        Text(entry.state.summary)
                            .font(.caption)
                            .fixedSize(horizontal: false, vertical: true)
                            .textSelection(.enabled)
                    }
                }
            }
        }
    }

    private func icon(for entry: LocalEnginePlanEntry) -> String {
        if case .running(let step) = engine.phase, step == entry.step {
            return "circle.dotted"
        }
        if entry.state.isBlocked { return "xmark.octagon.fill" }
        if entry.state.advisory != nil { return "exclamationmark.circle.fill" }
        if entry.state.actions.isEmpty { return "checkmark.circle.fill" }
        return "arrow.right.circle"
    }

    private func color(for entry: LocalEnginePlanEntry) -> Color {
        if entry.state.isBlocked { return .red }
        if entry.state.advisory != nil { return .orange }
        if entry.state.actions.isEmpty { return .green }
        return .secondary
    }

    // MARK: Acceptance

    private func qualificationSection(_ report: SiteQualificationReport) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Acceptance checks — \(report.generatedBy) on \(report.platform)")
                .font(.subheadline.weight(.semibold))
            Text(report.summaryLine)
                .font(.caption)
                .foregroundStyle(.secondary)
            // Rows, not a verdict: a report that only said "passed" would hide
            // the skip, which is the number that says how much was verified.
            ForEach(report.checks) { check in
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text(check.status.uppercased())
                        .font(.caption2.monospaced().weight(.semibold))
                        .foregroundStyle(statusColor(check.status))
                        .frame(width: 40, alignment: .leading)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(check.id)
                            .font(.caption.weight(.medium))
                        Text(check.observed)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            if let version = engine.engineVersion {
                Text("Engine version: \(version)")
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
        }
        .padding(10)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
    }

    private func statusColor(_ status: String) -> Color {
        switch status {
        case "pass": return .green
        case "warn": return .orange
        case "fail": return .red
        default: return .secondary
        }
    }

    private func skewNotice(_ text: String) -> some View {
        Label(text, systemImage: "info.circle")
            .font(.caption)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
    }

    // MARK: Controls

    private var controls: some View {
        VStack(alignment: .leading, spacing: 6) {
            // Why the primary is dim, in the sheet rather than only on hover.
            // Always-present so accepting a blocked step does not resize the
            // sheet under the pointer.
            Text(startIsBlocked
                ? "A step above is blocked — read its red row and clear the "
                    + "blocker; setup will not start over it."
                : " ")
                .font(.caption)
                .foregroundStyle(.orange)
                .lineLimit(1)
            HStack {
                Button("Re-check") { Task { await engine.refreshPlan() } }
                    .disabled(engine.isBusy)
                    .help(engine.isBusy
                        ? "not while setup is running — it is already reporting "
                            + "each step as it goes"
                        : "re-read what is already installed without changing "
                            + "anything")
                // The engine was copied by another build. A stopped engine
                // is refreshed without this button (at launch, and as a step
                // of Set Up); the button is for an engine with no stamp, and
                // for doing it now. The packages are kept.
                if let refresh = engine.refreshOffer {
                    Button("Refresh Engine") {
                        Task {
                            // A version whose lock moved needs its packages
                            // too: offer that at once, not as an advisory to
                            // find in the step list.
                            if await engine.refreshEngine(host: service),
                                engine.environmentSyncOffer != nil
                            {
                                confirmingSync = true
                            }
                        }
                    }
                    .disabled(engine.isBusy)
                    .help(
                        refresh.title + " — copies this app's engine and keeps the "
                            + "packages already installed. Stop the engine first if "
                            + "it is running.")
                }
                // The packages were installed from a different lock than the
                // tree's. Offered and confirmed with its size; the one
                // reinstall that runs unasked is the first launch after an
                // update whose confirmation stated it.
                if let sync = engine.environmentSyncOffer {
                    Button("Reinstall Packages…") { confirmingSync = true }
                        .disabled(engine.isBusy)
                        .help(
                            sync.title + " — downloads only what changed. Stop the "
                                + "engine first if it is running.")
                }
                Spacer()
                if engine.phase.isRunning, engine.offeredActionInFlight == nil {
                    // "Stop Setup", not "Cancel": the button beside it is
                    // Close, and one of the two aborts work while the other
                    // only dismisses (UI audit 2026-09-06).
                    Button("Stop Setup") { engine.cancel() }
                        .help(
                            "stops after the step in flight — nothing already "
                                + "installed is undone, and re-running continues")
                }
                Button("Close", role: .cancel) { dismiss() }
                    .keyboardShortcut(.cancelAction)
                    .help("close this sheet — any setup in flight keeps "
                        + "running, and reopening shows where it got to")
                Button(startTitle) {
                    engine.run(host: service)
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
                .disabled(engine.isBusy || startIsBlocked)
                .help(startHelp)
            }
        }
        .confirmationDialog(
            "Reinstall the engine's packages?",
            isPresented: $confirmingSync,
            titleVisibility: .visible
        ) {
            Button("Reinstall Packages", role: .destructive) {
                Task { await engine.syncEnvironment(host: service) }
            }
            Button("Not Now", role: .cancel) {}
        } message: {
            Text(syncConfirmationMessage)
        }
    }

    /// Carries the preamble's total line, so the figure in the dialog is the
    /// one the notice and the Activity feed state.
    private var syncConfirmationMessage: String {
        var parts = ["This engine's lock pins different packages from the ones installed."]
        // Name the environment it changes, so nobody confirms a sync of a
        // folder they did not expect.
        if case .syncEnvironment(_, let target, _, _)? = engine.environmentSyncOffer {
            parts.append("It changes the packages in \(target)/.venv.nosync.")
        }
        if let total = engine.environmentSyncPreamble.last { parts.append(total) }
        parts.append(Self.syncExplanation)
        parts.append("Stop the engine first if it is running.")
        return parts.joined(separator: " ")
    }

    private var startTitle: String {
        if case .ready = engine.phase { return "Re-verify" }
        return "Set Up"
    }

    private var startHelp: String {
        if case .ready = engine.phase {
            return "run every check again from the top — it re-verifies what "
                + "is installed and re-runs the acceptance checks; nothing "
                + "already installed is re-downloaded"
        }
        return "run the steps above in order — each checks what is already "
            + "there before it does anything, so stopping and re-running "
            + "continues rather than restarting"
    }

    private var startIsBlocked: Bool {
        engine.plan.contains { $0.state.isBlocked }
    }
}
