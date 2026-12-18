import AppKit
import ExperimentKit
import SwiftUI
import UniformTypeIdentifiers

/// Imports a natural language autoencoder's description into the workspace
/// on this Mac, through the same local owner as `science artifact-plan` and
/// `science artifact-import`.
///
/// This is not the lens dialog with a third kind. A lens import uploads a
/// tensor file to the connected workbench and publishes there. An
/// instrument's import reads a description only, and the request that uses
/// it is authored in this workspace and names the description by a
/// workspace path. So nothing is uploaded and no workbench is needed.
struct InstrumentImportSheet: View {
    let root: URL
    @Environment(\.dismiss) private var dismiss
    @State private var description: URL?
    @State private var review: InstrumentImportReview?
    @State private var status = ""
    @State private var failure: String?
    @State private var busy = false

    private static let summary =
        "Add an instrument that was trained elsewhere, so a direction can be described in words. "
        + "Only its description is imported. The tensor files are not read, copied, or needed on this Mac: "
        + "they are kept on the engine that runs the instrument."
    private static let chooseHelp =
        "Choose the import description (.json) prepared from the instrument's own source. It names the base "
        + "model, the layer the instrument reads, the verbalizer's prompt, and each tensor file by commit and "
        + "SHA-256. Keep any adapter configuration file it names beside it."
    private static let reviewHelp =
        "The review reads the description and any adapter configuration files it names, where they are. "
        + "It changes nothing. It uses the Python client on this Mac (Workspace → Research Setup), not a workbench."
    private static let importHelp =
        "Import publishes the reviewed description in this workspace, in a new folder named for the "
        + "instrument. It never replaces anything, and importing the same description again finds it."

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Import a natural language autoencoder").font(.title2)
                Spacer()
                Button("Done") { dismiss() }.disabled(busy)
            }
            Text(Self.summary).fixedSize(horizontal: false, vertical: true)
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    chooseBox
                    reviewBox
                }
            }
            HStack {
                Button("Import reviewed description", action: publish).disabled(review == nil || busy)
                if busy { ProgressView().controlSize(.small) }
            }
            Text(Self.importHelp).font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if !status.isEmpty { Text(status).font(.callout).textSelection(.enabled) }
            if let failure { Text(failure).foregroundStyle(.red).textSelection(.enabled) }
        }
        .padding(24).frame(width: 760, height: 760)
        .interactiveDismissDisabled(busy)
    }

    private var chooseBox: some View {
        GroupBox("1. Choose the description") {
            VStack(alignment: .leading, spacing: 10) {
                Text(Self.chooseHelp).fixedSize(horizontal: false, vertical: true)
                HStack {
                    Button("Choose description…", action: choose).disabled(busy)
                    Text(description?.lastPathComponent ?? "No description selected").foregroundStyle(.secondary)
                }
                Button("Copy instructions for my coding assistant", action: copyInstructions).disabled(busy)
            }.frame(maxWidth: .infinity, alignment: .leading).padding(8)
        }
    }

    private var reviewBox: some View {
        GroupBox("2. Review") {
            VStack(alignment: .leading, spacing: 10) {
                Text(Self.reviewHelp).fixedSize(horizontal: false, vertical: true)
                Text("Workspace: \(root.path)").font(.caption).textSelection(.enabled)
                Button("Review description", action: inspect).disabled(description == nil || busy)
                if let review { reviewed(review) }
            }.frame(maxWidth: .infinity, alignment: .leading).padding(8)
        }
    }

    @ViewBuilder private func reviewed(_ review: InstrumentImportReview) -> some View {
        Text("Instrument: \(review.instrumentID)").textSelection(.enabled)
        Text("Model: \(review.modelID)")
        Text("Trained on revision: \(review.modelRevision ?? "Unknown — retained as unknown")")
        Text("Reads: \(review.readSite)")
        Text("Injects at: \(review.injectionSite)")
        Text("Prompt: \(review.prompt)")
        Text("Convention: \(review.convention); residual width \(review.hiddenSize)")
        ForEach(review.adapters) { adapter in
            VStack(alignment: .leading, spacing: 2) {
                Text(adapter.summary)
                Text("Targets: \(adapter.targetModules)").font(.caption).foregroundStyle(.secondary)
            }
        }
        Text("Reconstructor: \(review.reconstructor)")
        Text("A wrong layer number still produces text. Check the read layer against the instrument's own code.")
            .font(.caption).foregroundStyle(.secondary)
        DisclosureGroup("Tensor files to place on the engine (\(review.tensorFiles.count))") {
            ForEach(review.tensorFiles) { file in
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(file.source) (\(file.size))").font(.caption)
                    Text("SHA-256 \(file.sha256)").font(.caption).foregroundStyle(.secondary)
                    Text("<lens library>/\(file.libraryPath)").font(.caption).foregroundStyle(.secondary)
                }.textSelection(.enabled)
            }
        }
        ForEach(review.warnings, id: \.self) {
            Text($0).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        Text("Will be published as \(review.instrumentRecord)").font(.caption).textSelection(.enabled)
    }

    private func choose() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]; panel.canChooseDirectories = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        review = nil; failure = nil
        do {
            try InstrumentImportReview.checkDescription(url)
            description = url
            status = "Description selected. Review it before importing."
        } catch {
            description = nil; status = ""
            failure = InstrumentImportReview.failureText(error)
        }
    }

    private func inspect() {
        guard let description else { return }
        review = nil
        perform {
            let plan = try await DiagnosticWorkspace.perform(
                "artifact-plan", payload: InstrumentImportReview.payload(description: description, workspaceRoot: root))
            review = try InstrumentImportReview(plan: plan)
            status = "Review the model, the layer, and the tensor files above, then import when ready."
        }
    }

    private func publish() {
        guard let description, let reviewed = review else { return }
        // Whatever happens, the plan on screen is spent: an import that is
        // declined means the description is no longer what was reviewed.
        review = nil
        perform {
            let result = try await DiagnosticWorkspace.perform(
                "artifact-import",
                payload: InstrumentImportReview.payload(
                    description: description, workspaceRoot: root, planSHA256: reviewed.planSHA256))
            status = try InstrumentImportReview.completion(result: result)
        }
    }

    private func copyInstructions() {
        let guide = (try? ScienceCatalog.guide("nla").text) ?? ""
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(InstrumentImportReview.assistantInstructions + "\n\n" + guide, forType: .string)
        status = "Instructions copied. Give them to your coding assistant with the instrument's source documentation."
    }

    private func perform(_ operation: @escaping @MainActor () async throws -> Void) {
        guard !busy else { return }
        busy = true; failure = nil
        Task {
            do { try await operation() } catch {
                status = ""
                failure = InstrumentImportReview.failureText(error)
            }
            busy = false
        }
    }
}
