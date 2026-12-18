import Foundation

/// What the app shows of a reviewed natural language autoencoder
/// description, read from the plan the import owner makes
/// (`science artifact-plan`, `kind: "nla"`).
///
/// An instrument is imported as a description only. The app does it in the
/// workspace on this Mac, through the same local owner as the command line,
/// because a request names the description by a workspace path. Nothing is
/// uploaded, and no tensor file is read: the plan lists each one with the
/// place it goes on the engine that runs the instrument.
///
/// Every line here is the plan's own fact, and nothing is derived that the
/// plan does not state. It is a summary: the prompt's text, each file's
/// role, and which blocks a limited adapter touches are in the plan
/// (`science artifact-plan --json`) and not here. A plan missing a fact this
/// summary shows is refused, not shown with a gap.
public struct InstrumentImportReview: Sendable, Equatable {
    /// One adapter of the verbalizer, in the order they are applied.
    public struct Adapter: Sendable, Equatable, Identifiable {
        public let id: Int
        public let summary: String
        public let targetModules: String
    }

    /// One tensor file the description declares. It is not on this Mac.
    public struct TensorFile: Sendable, Equatable, Identifiable {
        public let source: String
        public let size: String
        public let sha256: String
        public let libraryPath: String
        public var id: String { sha256 + "/" + source }
    }

    public let instrumentID: String
    public let instrumentRecord: String
    public let modelID: String
    public let modelRevision: String?
    public let workspaceRoot: String
    public let planSHA256: String
    public let readSite: String
    public let injectionSite: String
    public let prompt: String
    public let convention: String
    public let hiddenSize: Int
    public let adapters: [Adapter]
    public let tensorFiles: [TensorFile]
    public let reconstructor: String
    public let warnings: [String]

    /// The kind of description this review is for.
    public static let kind = "nla"

    /// Reads a plan. A plan for another kind of instrument, or one missing a
    /// fact the review shows, is refused.
    public init(plan: JSONValue) throws {
        guard case .object(let object) = plan, case .string(let kind)? = object["kind"] else {
            throw ExperimentError(reason: "The review returned no plan.")
        }
        guard kind == Self.kind else {
            throw ExperimentError(
                reason: "This description is for \(kind), not a natural language autoencoder. "
                    + Self.otherKindRepair(kind))
        }
        guard case .object(let details)? = object["details"] else { throw Self.incomplete("details") }
        instrumentID = try Self.text(details, "instrumentID")
        instrumentRecord = try Self.text(details, "instrumentRecord")
        modelID = try Self.text(object, "modelID")
        if case .string(let revision)? = object["modelRevision"] { modelRevision = revision } else { modelRevision = nil }
        workspaceRoot = try Self.text(object, "workspaceRoot")
        planSHA256 = try Self.text(object, "planSHA256")
        let layers = try Self.whole(details, "layerCount")
        readSite = try Self.site(details, "readSite", layers: layers)
        injectionSite = try Self.site(details, "injectionSite", layers: layers)
        let tokens = try Self.whole(details, "promptTokens")
        let position = try Self.whole(details, "injectionPosition")
        prompt = "\(tokens) tokens; the activation enters at position \(position), counted from 0"
        convention = try Self.text(details, "convention")
        hiddenSize = try Self.whole(details, "hiddenSize")
        guard case .array(let listed)? = details["adapters"], !listed.isEmpty else { throw Self.incomplete("adapters") }
        adapters = try listed.enumerated().map { index, value in try Self.adapter(value, index: index) }
        guard case .array(let files)? = details["tensorFiles"] else { throw Self.incomplete("tensorFiles") }
        tensorFiles = try files.map(Self.tensorFile)
        reconstructor = try Self.text(details, "reconstructor")
        guard case .array(let notes)? = object["warnings"] else { throw Self.incomplete("warnings") }
        warnings = notes.compactMap { if case .string(let text) = $0 { text } else { nil } }
        guard warnings.count == notes.count else { throw Self.incomplete("warnings") }
        // The plan must say that it read no tensor file. A plan that says
        // otherwise is not this import.
        guard details["tensorFilesRead"] == .bool(false) else { throw Self.incomplete("tensorFilesRead") }
    }

    /// The sentence the import answers with: what was imported and the file
    /// a request names, or that the workspace already held the instrument.
    /// The import owner writes it, so the app and both command lines say the
    /// same thing.
    public static func completion(result: JSONValue) throws -> String {
        guard case .object(let object) = result, object["kind"] == .string(kind),
            case .string(let said)? = object["message"]
        else { throw ExperimentError(reason: "The import returned no result.") }
        return said
    }

    /// What the dialog says when a review or an import is declined: the
    /// refusal's sentence, then its repair, as the command lines show them.
    ///
    /// A repair that only says how to run a command again is left out: the
    /// dialog has a button for that. A missing or mismatched Python client is
    /// said in the app's own words, with the app's next step.
    public static func failureText(_ error: any Error) -> String {
        if let refusal = error as? DiagnosticWorkspace.Refusal {
            return joined(refusal.reason, refusal.repairAction)
        }
        if let known = error as? ExperimentError {
            if let failure = known.clientIdentityFailure { return failure.appSummary + " " + failure.appNextStep }
            return joined(known.reason, known.malformedInvocation?.repairAction)
        }
        return error.localizedDescription
    }

    static func joined(_ reason: String, _ repair: String?) -> String {
        guard let repair, !repair.isEmpty else { return reason }
        let commandLineOnly = ["`science ", "--help", "run the command again", "command-line verb"]
        return commandLineOnly.contains(where: repair.contains) ? reason : reason + " " + repair
    }

    /// Checks a chosen file before anything is asked of the import owner:
    /// it must be a small JSON description whose kind is `nla`. A lens or an
    /// SAE decoder description is turned away here, so its tensor file is
    /// never read by this dialog.
    public static func checkDescription(_ url: URL) throws {
        struct Kind: Decodable { let kind: String }
        let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
        guard ((attributes[.size] as? NSNumber)?.intValue ?? Int.max) <= 1_048_576 else {
            throw ExperimentError(reason: "Choose the small JSON description, not a tensor file.")
        }
        guard let value = try? JSONDecoder().decode(Kind.self, from: Data(contentsOf: url)) else {
            throw ExperimentError(
                reason: "This file is not an import description: it is not a JSON object with a kind. "
                    + "docs/NLA-INSTRUMENTS.md gives the fields.")
        }
        guard value.kind == kind else {
            throw ExperimentError(
                reason: "This description is for \(value.kind), not a natural language autoencoder. "
                    + otherKindRepair(value.kind))
        }
    }

    /// The request the app sends for a review, and again with the reviewed
    /// hash for the import. Both paths are full paths: the description is
    /// read where it is, and nothing is copied before the review.
    public static func payload(description: URL, workspaceRoot: URL, planSHA256: String? = nil) -> [String: JSONValue] {
        var payload: [String: JSONValue] = [
            "workspaceRoot": .string(workspaceRoot.path), "descriptionFile": .string(description.path),
        ]
        if let planSHA256 { payload["planSHA256"] = .string(planSHA256) }
        return payload
    }

    /// What to hand a coding assistant with the instrument's source files.
    public static let assistantInstructions = """
        Help me prepare a SteerLab import description (kind "nla") for a natural language autoencoder that was trained elsewhere, from its published files and documentation.
        Read the repository's docs/NLA-INSTRUMENTS.md for the exact JSON fields and an example.
        Take every value from the instrument's own source, not from memory: the base model, the layer it reads as a 0-based block output, the injection site and token, the verbalizer's prompt and its token ids, and each tensor file's repository, 40-character commit, path, size, and SHA-256. Ask me about anything the source does not state; do not guess it. Leave an unknown modelRevision null.
        Where an adapter was published with an adapter_config.json, keep that file beside the description and name it as the adapter's configFile.
        Do not download tensor files to this Mac, run the checkpoint's own code, train anything, or transfer files until we agree to those actions. The import reads the description only; the tensor files go on the engine that runs the instrument.
        """

    // MARK: Reading the plan

    private static func otherKindRepair(_ kind: String) -> String {
        switch kind {
        case "jlens": "Import a lens from the J-lens library's own import button."
        case "sae-decoder": "Import an SAE decoder from Add an SAE feature, in Concepts & Vectors."
        default: "Choose a description whose kind is nla."
        }
    }

    private static func incomplete(_ key: String) -> ExperimentError {
        ExperimentError(
            reason: "The review is missing \(key), so it cannot be shown in full. "
                + "Nothing was imported. Use science artifact-plan to read the whole plan.")
    }

    private static func text(_ object: [String: JSONValue], _ key: String) throws -> String {
        guard case .string(let value)? = object[key], !value.isEmpty else { throw incomplete(key) }
        return value
    }

    private static func whole(_ object: [String: JSONValue], _ key: String) throws -> Int {
        guard case .number(let value)? = object[key], let exact = Int(exactly: value), exact >= 0 else {
            throw incomplete(key)
        }
        return exact
    }

    private static func site(_ details: [String: JSONValue], _ key: String, layers: Int) throws -> String {
        guard case .object(let site)? = details[key] else { throw incomplete(key) }
        let block = try whole(site, "block")
        let name = try text(site, "site")
        // The one site this version reads; any other is shown as it is named.
        let place = name == "resid_post" ? "the output of block \(block)" : "\(name) at block \(block)"
        return "\(place) of \(layers), counted from 0"
    }

    private static func number(_ value: Double) -> String {
        if let exact = Int(exactly: value) { return String(exact) }
        return String(format: "%.4g", value)
    }

    /// Decimal units, written the same way on every Mac.
    static func size(_ bytes: Int) -> String {
        let value = Double(bytes)
        if value >= 1e9 { return String(format: "%.2f GB", value / 1e9) }
        if value >= 1e6 { return String(format: "%.1f MB", value / 1e6) }
        return "\(bytes) bytes"
    }

    private static func adapter(_ value: JSONValue, index: Int) throws -> Adapter {
        guard case .object(let entry) = value else { throw incomplete("adapters[\(index)]") }
        let rank = try whole(entry, "rank")
        guard case .number(let alpha)? = entry["alpha"], case .number(let scale)? = entry["scale"],
            case .bool(let stabilized)? = entry["rankStabilized"],
            case .array(let modules)? = entry["targetModules"]
        else { throw incomplete("adapters[\(index)]") }
        let source = try text(entry, "numbersFrom")
        let rule = stabilized ? "alpha / sqrt(rank)" : "alpha / rank"
        let origin = source == "configFile" ? "its configuration file" : "the description"
        var line = "Adapter \(index + 1): rank \(rank), alpha \(number(alpha)), scale \(number(scale)) (\(rule)), "
        line += modules.count == 1 ? "1 target module" : "\(modules.count) target modules"
        if case .array(let limited)? = entry["layers"] {
            line += limited.count == 1 ? ", in 1 block only" : ", in \(limited.count) blocks only"
        }
        let names = modules.compactMap { if case .string(let name) = $0 { name } else { nil } }
        guard names.count == modules.count else { throw incomplete("adapters[\(index)]") }
        return Adapter(
            id: index, summary: line + "; numbers from \(origin)", targetModules: names.joined(separator: ", "))
    }

    private static func tensorFile(_ value: JSONValue) throws -> TensorFile {
        guard case .object(let entry) = value else { throw incomplete("tensorFiles") }
        let bytes = try whole(entry, "bytes")
        let revision = try text(entry, "revision")
        return TensorFile(
            source: try text(entry, "repository") + " @ " + String(revision.prefix(12)) + " : " + (try text(entry, "path")),
            size: size(bytes),
            sha256: try text(entry, "sha256"),
            libraryPath: try text(entry, "libraryPath"))
    }
}
