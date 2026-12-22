import Foundation
import SteeringKit

// =============================================================================
// Strict flag parsing and the agent-path invocation (WP0-AGENT-SURFACE-AUDIT
// §7 step 5, punch-list P0-4).
//
// Until now every non-cluster verb read its flags with an ad-hoc
// `args.firstIndex(of:)` scan, which means an argument list is never
// VALIDATED: a mistyped `--reivsion` is not an error, it is a silently
// unpinned model revision, and `--pool-from` typed as `--poolfrom` silently
// changes the reading position of every vector the study extracts. The audit's
// dry run found this on the live surface and escalated it to P0-4: "a typo'd
// semantic flag changes study meaning with no signal".
//
// The fix is the one `cluster` already has (`ClusterCLIParser`): a declared
// flag set per verb, and anything else is a usage error — exit 64, in BOTH
// output modes, before the verb does any work. That last clause is the point.
// A refusal after the first concept is pinned is not much better than no
// refusal at all.
//
// The table is also what step 11 generates `--help` and `CLI-REFERENCE.md`
// from; it is written as data for that reason and not folded into the switch
// statements it guards.
// =============================================================================

/// One verb's declared argument surface.
public struct ExperimentCLIVerbSpec: Sendable {

    /// The verb family — `experiment`, `data`, `vectors`, `remote`,
    /// `workspace`, `docs`.
    public let namespace: String
    /// The sub-verb as typed, e.g. `attach`. EMPTY for a family that IS one
    /// verb and takes no sub-verb — `init`, whose whole spelling is
    /// `steerlab-cli init [--home <dir>]`. A bare-verb spec is looked up when
    /// the argument list opens with a flag (or is empty), and everything else
    /// about it — strict flags, `--help`, the envelope, the generated
    /// reference region — is identical to a two-word verb's.
    public let verb: String
    /// The positional arguments, spelled as `--help` and the reference
    /// document print them: `<name> <concept>…`. Empty when the verb takes
    /// none. CONTRACT TEXT (step 11) — neutral, imperative, agent-readable.
    public let positional: String
    /// One line saying what running the verb does. CONTRACT TEXT: it is what
    /// `--help` renders and what the generated `CLI-REFERENCE.md` regions
    /// carry, so it states the effect, not the rationale.
    public let purpose: String
    /// Flags that stand alone.
    public let booleanFlags: Set<String>
    /// Flags that take the next argument as their value.
    public let valueFlags: Set<String>
    /// Flags the verb REFUSES without. Rendered unbracketed in `--help` and in
    /// the reference document, because "optional" and "the verb will not run
    /// without it" are the difference between a usable synopsis and a
    /// misleading one.
    public let requiredFlags: Set<String>
    /// True when the verb already owns `--out` with a meaning of its own, so
    /// the shared "write the envelope here" flag must not steal it.
    /// `remote fetch` and `remote import` are the two: their `--out` is the
    /// download DIRECTORY, and quietly repurposing it would send an evidence
    /// bundle somewhere the caller did not ask for.
    public let ownsOutFlag: Bool
    /// True when this verb historically spelled `--json <path>` — a file
    /// destination rather than a mode. Accepted for one release with a
    /// deprecation warning (audit §2.2); `--out <path>` is the replacement.
    public let acceptsLegacyJSONPath: Bool
    /// Flags this verb does NOT accept but a caller plausibly reaches for
    /// here, mapped to the command that does own them.
    ///
    /// The case that earned it: `set-sweep-grid` and `set-sweep-selection`
    /// write two halves of ONE manifest block, so `--objective` typed on the
    /// grid verb is not a typo — it is a correct intent aimed one verb over.
    /// The generic refusal ("accepts: …") answers a different question, and
    /// leaves the caller to infer which of twenty-three verbs owns the field.
    /// Declaring the owner as DATA keeps the pointer beside the split it
    /// describes.
    public let redirectedFlags: [String: String]

    public init(
        namespace: String, verb: String,
        positional: String = "", purpose: String = "",
        booleanFlags: Set<String> = [], valueFlags: Set<String> = [],
        requiredFlags: Set<String> = [],
        ownsOutFlag: Bool = false, acceptsLegacyJSONPath: Bool = false,
        redirectedFlags: [String: String] = [:]
    ) {
        self.namespace = namespace
        self.verb = verb
        self.positional = positional
        self.purpose = purpose
        self.booleanFlags = booleanFlags
        self.valueFlags = valueFlags
        self.requiredFlags = requiredFlags
        self.ownsOutFlag = ownsOutFlag
        self.acceptsLegacyJSONPath = acceptsLegacyJSONPath
        self.redirectedFlags = redirectedFlags
    }

    /// `experiment attach` — the verb as it is typed and as the envelope
    /// header carries it. A bare-verb spec's label is the family alone
    /// (`init`), never `init ` with a trailing space: the label is what
    /// `--help` prints and what the envelope's `verb` carries, and both have
    /// to be typeable.
    public var label: String { verb.isEmpty ? namespace : "\(namespace) \(verb)" }

    /// Every flag this verb accepts, including the shared agent flags, sorted
    /// — the list a refusal prints so the repair is mechanical.
    ///
    /// `--help` is in the list from step 11 on: it is a DECLARED flag on every
    /// verb, and a caller told "this verb accepts …" should be told the one
    /// flag that answers the question it just failed to answer for itself.
    public var declaredFlags: [String] {
        var flags = booleanFlags.union(valueFlags)
        flags.insert(ExperimentCLIParser.helpFlag)
        flags.insert(ExperimentCLIParser.jsonFlag)
        if !ownsOutFlag { flags.insert(ExperimentCLIParser.outFlag) }
        return flags.sorted()
    }
}

/// A flag this verb does not accept. Exit 64 (`EX_USAGE`) in both output
/// modes: the audit's compatibility posture holds human exit codes still for
/// refusals, but a MALFORMED INVOCATION was never a refusal — `cluster` has
/// exited 64 for it since Phase C, and `steerlab-cli` with no arguments at all
/// already does.
public struct ExperimentCLIUsageError: Error, CustomStringConvertible, Equatable {

    /// The offending token, e.g. `--reivsion`.
    public let flag: String
    /// The verb as typed, e.g. `experiment attach`.
    public let verb: String
    /// Every flag the verb does accept.
    public let declaredFlags: [String]
    /// The verb that DOES own this flag, when the table declares one
    /// (`ExperimentCLIVerbSpec.redirectedFlags`). nil for an ordinary typo.
    public let ownedBy: String?
    /// A DECLARED value flag that arrived with no value: the metavar it wanted
    /// (`CLIFlagVocabulary.metavar`). nil for an ordinary undeclared-flag
    /// error, which is what every other field describes.
    public let expectedValue: String?
    /// The token standing where the value should have been — another of this
    /// verb's own declared flags, which cannot be a value. nil when the flag
    /// simply ended the argument list.
    public let followedBy: String?
    /// The verb's one-line synopsis, the runnable repair for a missing value
    /// (the flag list alone would answer a question nobody asked: the flag was
    /// right, its value was absent).
    public let usage: String?

    public init(
        flag: String, verb: String, declaredFlags: [String],
        ownedBy: String? = nil, expectedValue: String? = nil,
        followedBy: String? = nil, usage: String? = nil
    ) {
        self.flag = flag
        self.verb = verb
        self.declaredFlags = declaredFlags
        self.ownedBy = ownedBy
        self.expectedValue = expectedValue
        self.followedBy = followedBy
        self.usage = usage
    }

    public var reason: String {
        if let expectedValue {
            let head = "flag \(flag) expects a value (\(expectedValue))"
            guard let followedBy else { return head + " and none followed" }
            return head + " and none followed — the next token \(followedBy) "
                + (declaredFlags.contains(followedBy)
                    ? "is another \(verb) flag, not a value"
                    : "is flag-shaped, not a value")
        }
        guard let ownedBy else { return "\(verb) does not accept \(flag)" }
        return "\(flag) is \(ownedBy)'s flag, not \(verb)'s"
    }

    /// The envelope's failure code. A declared flag missing its value is not
    /// an unknown flag — the caller spelled it right — so it says so.
    public var code: String {
        expectedValue == nil ? Self.code : "missingFlagValue"
    }

    public var repairAction: String {
        if let usage, expectedValue != nil { return usage }
        if let ownedBy {
            // The owner FIRST: the caller's intent was right and only aimed
            // one verb over, so the runnable answer is the other command, not
            // this one's flag list. The list still follows, because the next
            // question is what this verb would have taken.
            return "steerlab-cli \(ownedBy) <name> \(flag) <value>"
                + (declaredFlags.isEmpty
                    ? ""
                    : "  ; \(verb) accepts: "
                        + declaredFlags.joined(separator: " "))
        }
        return declaredFlags.isEmpty
            ? "\(verb) takes no flags — remove \(flag)"
            : "\(verb) accepts: \(declaredFlags.joined(separator: " "))"
    }

    /// Rendered exactly as every other runner failure is: `reason` on the
    /// first line, the repair indented on the second.
    public var description: String { reason }

    public static let code = "unknownFlag"
}

/// One parsed agent-path invocation: which verb, what is left for it to read,
/// and the two shared agent flags lifted out of the way.
public struct ExperimentCLIInvocation: Sendable {

    /// The verb family — `arguments[1]`.
    public var namespace: String
    /// The sub-verb, when one was given and recognised.
    public var verb: String?
    /// What the verb dispatch sees: the sub-verb and its own arguments, with
    /// the shared agent flags removed. A legacy `--json <path>` is left IN,
    /// because the verb that owns that spelling still reads it.
    public var args: [String]
    /// `--json`: one envelope document on stdout, diagnostics on stderr.
    public var json: Bool
    /// `--out <path>`: write the same document to a file.
    public var outPath: String?
    /// Deprecation notices to print on stderr before the verb runs.
    public var deprecations: [String]
    /// `--help`: print the declared surface and run nothing. Exit 0 — asking
    /// what a verb accepts is not an error, and an agent that has to parse a
    /// failure to read a manual has no manual.
    public var help: Bool

    public init(
        namespace: String, verb: String?, args: [String], json: Bool = false,
        outPath: String? = nil, deprecations: [String] = [], help: Bool = false
    ) {
        self.namespace = namespace
        self.verb = verb
        self.args = args
        self.json = json
        self.outPath = outPath
        self.deprecations = deprecations
        self.help = help
    }

    /// The verb label the envelope's header carries — exactly as typed.
    public var label: String {
        verb.map { "\(namespace) \($0)" } ?? namespace
    }
}

/// The declared argument surface of every agent-path verb, and the strict
/// parse over it.
public enum ExperimentCLIParser {

    /// The mode flag. Boolean everywhere from this step forward.
    public static let jsonFlag = "--json"
    /// The file form, replacing the historical `--json <path>`.
    public static let outFlag = "--out"
    /// Print the verb's declared surface and run NOTHING. Declared on every
    /// verb from step 11 on: until then a strict parser answered `--help` with
    /// exit 64, which is the one refusal a caller cannot repair by reading it.
    public static let helpFlag = "--help"

    /// Flags every `remote` verb shares — the site-resolution preamble.
    private static let remoteConnection: Set<String> = ["--site", "--url", "--token"]
    private static let modelPreparationConnection: Set<String> = ["--site", "--url"]
    /// Where a playground's engine is: a saved cluster site, or a workbench
    /// engine by address. `--local` (this Mac's Python engine) is the third
    /// way, a flag with no value. No token is ever typed.
    private static let playgroundConnection: Set<String> = ["--site", "--url"]

    /// Python twin: `science_commands.LENS_REFERENCE_PURPOSE`.
    static let lensReferencePurpose =
        "With --lens-reference, a request that names a lens refers to the copy in the site's lens "
        + "library and leaves the lens file out; send the lens once with lens-push first."
    /// Python twin: `science_commands.LENS_COPY_PURPOSE`.
    static let lensCopyPurpose =
        "Copy a lens from another workspace on this machine into this one, under the same name and "
        + "record. Reviews by default and writes nothing; repeat with the --plan-sha256 the review "
        + "shows to copy it. Each file is checked before and after, and on macOS the copy is a clone "
        + "that uses no extra disk space where the filesystem allows. A lens already here under that "
        + "name is not copied again; its converted file is put back if it is missing. The answer lists "
        + "any other names under which this workspace holds the same lens. "
        + ScienceFiles.pathNote("--from")
    /// Python twin: `science_commands.LENS_PUSH_PURPOSE`.
    static let lensPushPurpose =
        "Send a workspace lens to the site's lens library once, in parts that follow its layers, each "
        + "checked, and register its record there. Sends only what the site lacks, so it can be run "
        + "again after an interruption. With --adopt, the site checks and keeps a copy already on it, "
        + "and nothing is uploaded."
    /// Python twin: `science_commands.LENS_STATUS_PURPOSE`.
    static let lensStatusPurpose =
        "Report whether the site's lens library holds a workspace lens and whether the site has its "
        + "record. Reads only."
    /// Python twin: `science_commands.ARTIFACT_IMPORT_PURPOSE`.
    static let artifactImportPurpose =
        "Import the reviewed instrument into the workspace. A lens is named from its reviewed files, "
        + "so importing the same files again finds the same lens, and puts its converted file back if "
        + "it is missing. A natural language autoencoder is imported as a description only: its tensor "
        + "files stay on the engine that runs it."

    /// The table. Data on purpose: step 11 generates `--help` and the
    /// reference document's flag rows from it, and a switch statement cannot
    /// be enumerated.
    public static let specs: [ExperimentCLIVerbSpec] = [
        .init(namespace: "science", verb: "evidence-analyze", positional: "<path>", purpose: "Compare retained probe readings and requested/applied policy actions in a run."),
        .init(namespace: "science", verb: "policy-list", purpose: "List saved intervention policies."),
        .init(namespace: "science", verb: "policy-inspect", positional: "<path>", purpose: "Inspect a policy and its exact input bindings."),
        .init(namespace: "science", verb: "policy-review", positional: "<settings.json>", purpose: "Review policy settings and embed their exact input bytes. Addition strengths are in residual-norm units unless an action chooses a raw multiplier. A span policy acts only while the model reads a declared part of the prompt; settings that name one in controlOf derive its matched control. " + ScienceFiles.pathNote("<settings.json>")),
        .init(namespace: "science", verb: "policy-publish", positional: "<settings.json>", purpose: "Publish the reviewed policy, with the strength units its review recorded, as an immutable artifact. " + ScienceFiles.pathNote("<settings.json>"), valueFlags: ["--plan-sha256"], requiredFlags: ["--plan-sha256"]),
        .init(namespace: "science", verb: "policy-attach-review", positional: "<settings.json>", purpose: "Review a new agent version with the selected policies. Its static vectors and adapters are kept unless the settings set staticSteering to remove. " + ScienceFiles.pathNote("<settings.json>")),
        .init(namespace: "science", verb: "policy-attach", positional: "<settings.json>", purpose: "Create the reviewed agent version without editing its source. " + ScienceFiles.pathNote("<settings.json>"), valueFlags: ["--plan-sha256"], requiredFlags: ["--plan-sha256"]),
        .init(namespace: "science", verb: "measurements-review", positional: "<experiment>", purpose: "Review probe measurement settings and pinned inputs for a draft study. " + ScienceFiles.pathNote("--settings"), valueFlags: ["--settings"], requiredFlags: ["--settings"]),
        .init(namespace: "science", verb: "measurements-save", positional: "<experiment>", purpose: "Save reviewed probe measurement settings to the unchanged draft. " + ScienceFiles.pathNote("--settings"), valueFlags: ["--settings", "--plan-sha256"], requiredFlags: ["--settings", "--plan-sha256"]),
        .init(namespace: "science", verb: "probe-list", purpose: "List portable and legacy probes in the local workspace without changing artifacts."),
        .init(namespace: "science", verb: "probe-inspect", positional: "<path>", purpose: "Inspect exact probe bytes, score meaning, and provenance limitations."),
        .init(namespace: "science", verb: "corpus-preview", positional: "<spec.json>", purpose: "Read chosen data sources and capture a fitting corpus preview; public dataset files may download. " + ScienceFiles.pathNote("<spec.json>")),
        .init(namespace: "science", verb: "corpus-publish", positional: "<preview-id>", purpose: "Save the reviewed fitting corpus and provenance in a new directory.", valueFlags: ["--plan-sha256", "--destination"], requiredFlags: ["--plan-sha256", "--destination"]),
        .init(namespace: "science", verb: "artifact-plan", positional: "<description.json>", purpose: "Inspect a custom lens, an SAE decoder, or a natural language autoencoder description and hash its source files without publishing."),
        .init(namespace: "science", verb: "artifact-import", positional: "<description.json>", purpose: artifactImportPurpose, valueFlags: ["--plan-sha256"], requiredFlags: ["--plan-sha256"]),
        .init(namespace: "science", verb: "sae-check", positional: "<roster-path>", purpose: "Inspect the SAE roster and qualification warnings without a model."),
        .init(namespace: "science", verb: "sae-show", positional: "<qualification-path>", purpose: "Inspect an existing qualification record without changing its scientific status."),
        .init(namespace: "science", verb: "sae-pin-plan", positional: "<roster-path>", purpose: "Review roster and draft bytes before pinning.", valueFlags: ["--experiment"], requiredFlags: ["--experiment"]),
        .init(namespace: "science", verb: "sae-pin", positional: "<roster-path>", purpose: "Pin the reviewed roster to the unchanged draft.", valueFlags: ["--experiment", "--plan-sha256"], requiredFlags: ["--experiment", "--plan-sha256"]),
        .init(namespace: "science", verb: "interview", positional: "<operation>", purpose: "Read the shared method interview and exact form fields."),
        .init(namespace: "science", verb: "draft", positional: "<operation>", purpose: "Review conceptual answers, a machine request and its input hashes. " + ScienceFiles.pathNote("--answers"), valueFlags: ["--answers"], requiredFlags: ["--answers"]),
        .init(namespace: "science", verb: "publish", positional: "<operation>", purpose: "Publish the reviewed request and rationale in a new requests directory. " + ScienceFiles.pathNote("--answers"), valueFlags: ["--answers", "--destination", "--plan-sha256"], requiredFlags: ["--answers", "--destination", "--plan-sha256"]),
        .init(namespace: "science", verb: "input-plan", positional: "<request.json>", purpose: "Discover and hash local diagnostic inputs using the portable archive owner. " + ScienceFiles.pathNote("<request.json>") + " " + lensReferencePurpose, booleanFlags: ["--lens-reference"]),
        .init(namespace: "science", verb: "package", positional: "<request.json>", purpose: "Package exactly the reviewed diagnostic inputs for permitted transfer. Inputs that carry custom code need each SHA-256 the input plan shows, in --custom-code-sha256. " + ScienceFiles.pathNote("<request.json>", "--archive") + " " + lensReferencePurpose, booleanFlags: ["--lens-reference"], valueFlags: ["--archive", "--plan-sha256", "--custom-code-sha256"], requiredFlags: ["--archive", "--plan-sha256"]),
        .init(namespace: "science", verb: "lens-copy", positional: "<lensID>", purpose: lensCopyPurpose, valueFlags: ["--from", "--plan-sha256"], requiredFlags: ["--from"]),
        .init(namespace: "science", verb: "import", positional: "<archive.tar.gz>", purpose: "Verify and import diagnostic evidence into this workspace without replacing outputs. " + ScienceFiles.pathNote("<archive.tar.gz>"), valueFlags: ["--sha256"], requiredFlags: ["--sha256"]),
        .init(namespace: "science", verb: "custody", purpose: "Reverify and list local diagnostic evidence receipts for offline inspection."),
        .init(namespace: "science", verb: "verify-custody", positional: "<receipt-sha256>", purpose: "Verify the retained diagnostic archive and every expanded output file."),
        .init(namespace: "science", verb: "report", positional: "<run-folder-or-report.json>", purpose: ScienceReport.purpose, valueFlags: ["--out"], ownsOutFlag: true),
        .init(namespace: "science", verb: "list", purpose: "List shipped methods, supported operation interfaces and engine restrictions; does not execute. With --brief, return a short index instead: ids, titles, one line of purpose each, and where each operation runs.", booleanFlags: ["--brief"]),
        .init(namespace: "science", verb: "guide", positional: "<method>", purpose: "Read the shared method guide, dataset schemas and coworker/reviewer instructions."),
        .init(namespace: "science", verb: "operation", positional: "<operation>", purpose: "Inspect exact public execution paths, outputs, restrictions, and where it runs on each backend for one operation."),
        // results — take a study's stored results elsewhere. The export is
        // the Python client's (`ResultsExport`); `--out` here is the folder
        // the export is written into, so the verb owns the flag.
        .init(
            namespace: "results", verb: "export", positional: "<study>",
            purpose: "Export a completed run's results into a new folder outside "
                + "runs/: tables that open in R, Stata, SPSS, or a spreadsheet, "
                + "transcripts for coding by hand, a methods summary, and a "
                + "codebook. Runs no model, and recalculates nothing.",
            valueFlags: ["--run", "--out"], ownsOutFlag: true),
        // The same results as one readable page; `--out` is the page's file.
        .init(
            namespace: "results", verb: "report", positional: "<study>",
            purpose: ResultsReport.purpose, valueFlags: ["--run", "--out"], ownsOutFlag: true),
        // A run's stored choices read again with the current parser; the
        // Python client's check (`ChoiceCheck`). Writes nothing.
        .init(
            namespace: "results", verb: "check-choices", positional: "<study>",
            purpose: ChoiceCheck.purpose, valueFlags: ["--run"]),
        // init — the home layout (GENERAL-DISTRIBUTION-WORK-PLAN decision 8,
        // work item (a)). The one BARE verb: a git repository cannot ship its
        // own parent directory, so the home folder that holds `Workspaces/`,
        // `Sites/`, and the checkout as siblings has to be materialized once,
        // and `steerlab-cli init` is how a first-run caller types that. It
        // creates directories and nothing else — no workspace, no git, no
        // persisted preference — so the workspace resolution chain is exactly
        // what it was.
        .init(
            namespace: "init", verb: "",
            purpose: "Create the SteerLab home layout's Workspaces/ and Sites/ "
                + "directories (default home ~/SteerLab).",
            valueFlags: ["--home"]),

        .init(namespace: "setup", verb: "start", positional: "<directory>", purpose: "Open or explicitly create a workspace and return readiness plus agent handoff.", booleanFlags: ["--create"]),

        // Lightweight client setup, independent of model execution.
        .init(namespace: "setup", verb: "inspect", purpose: "Inspect client and workspace readiness; execution is assessed separately."),
        .init(namespace: "setup", verb: "plan", purpose: "Review client setup without downloading anything.", valueFlags: ["--release", "--runtime"]),
        .init(namespace: "setup", verb: "apply", purpose: "Install the lightweight client from an approved current plan.", booleanFlags: ["--yes"], valueFlags: ["--release", "--runtime", "--expect"], requiredFlags: ["--expect", "--yes"]),
        .init(namespace: "setup", verb: "repair", purpose: "Activate a verified new environment while retaining the old one.", booleanFlags: ["--yes"], valueFlags: ["--release", "--runtime", "--expect"], requiredFlags: ["--expect", "--yes"]),

        // workspace
        .init(
            namespace: "workspace", verb: "init", positional: "<path>",
            purpose: "Create and seed a data workspace, and git-init it. With "
                + "--demo, open a verified copy of a Demo Workspace there instead.",
            valueFlags: ["--demo"]),

        .init(namespace: "workspace", verb: "inspect", purpose: "Inspect an existing workspace without modifying it."),
        .init(namespace: "workspace", verb: "handoff", purpose: "Return the first steps for a coding assistant: the study interview, the short method index, and how to work with the researcher."),
        .init(namespace: "workspace", verb: "guide", positional: "[<topic>]", purpose: "List the agent guide topics, or print one topic with this client's commands."),

        // data
        .init(
            namespace: "data", verb: "check", positional: "<experiment>",
            purpose: "Report which study-data inputs the manifest still needs."),

        .init(
            namespace: "data", verb: "custody", positional: "<run-id>",
            purpose: "List local import receipts for a run; use verify-custody to check current archive and evidence bytes."),
        .init(
            namespace: "data", verb: "verify-custody", positional: "<receipt-sha256>",
            purpose: "Verify a retained evidence archive and imported files against a local custody receipt; no network or cleanup."),
        // The same verb, flags, refusals, and output bytes as the Python
        // client's `steerlab concept import-chat` (`ChatConceptImport`).
        .init(
            namespace: "concept", verb: "import-chat", positional: "<name>",
            purpose: "Create a concept from two row-aligned chat-format JSONL files, keeping each pair's assistant replies as its positive and negative stimuli; optionally hold out pairs as its validation set.",
            valueFlags: ["--positive", "--negative", "--validation-pairs", "--seed"],
            requiredFlags: ["--positive", "--negative"]),

        // playground — the app's playground from the command line (public
        // issue #23). Exploratory: nothing these verbs write is evidence.
        .init(
            namespace: "playground", verb: "start",
            purpose: "Report the engine a playground will use. On a cluster, start a GPU session for it; a session spends allocation, so it starts only with --allow-gpu-session.",
            booleanFlags: ["--local", "--allow-gpu-session"],
            valueFlags: playgroundConnection.union([
                "--gres", "--partition", "--walltime", "--idle-minutes", "--memory", "--cpus",
            ])),
        .init(
            namespace: "playground", verb: "status",
            purpose: "Say whether the GPU session is queued, starting, or ready, how long it may still sit idle, and which models are loaded.",
            booleanFlags: ["--local"], valueFlags: playgroundConnection),
        .init(
            namespace: "playground", verb: "stop",
            purpose: "End the GPU session. On an engine with no sessions, unload its models and leave it running.",
            booleanFlags: ["--local"], valueFlags: playgroundConnection),
        .init(
            namespace: "playground", verb: "load", positional: "<model>",
            purpose: "Load a model for the playground. A model that cannot fit the session's GPU is refused first, and a load that would download the model, or that may, runs only with --allow-download.",
            booleanFlags: ["--local", "--allow-download"],
            valueFlags: playgroundConnection.union(["--revision", "--dtype"])),
        .init(
            namespace: "playground", verb: "unload", positional: "[<model>]",
            purpose: "Unload one model, or every idle model when none is named.",
            booleanFlags: ["--local"], valueFlags: playgroundConnection),
        .init(
            namespace: "playground", verb: "say",
            purpose: "Generate one turn with a model that is already loaded, and record it in a transcript: with --text, answer a new user turn; with --continue, continue the last assistant turn from where it stops. Steer with a stored agent, with cells given by hand, or not at all. It never loads a model. Exploratory; strengths are free.",
            booleanFlags: ["--local", "--continue", "--thinking"],
            valueFlags: playgroundConnection.union([
                "--transcript", "--text", "--text-file", "--agent", "--vector", "--layer",
                "--strength", "--mode", "--centering", "--band-width", "--model",
                "--revision", "--system", "--temperature", "--max-tokens", "--prompt-mode",
            ]),
            requiredFlags: ["--transcript"]),
        .init(
            namespace: "playground", verb: "seed",
            purpose: "Add a turn to a transcript without generating. An assistant turn added this way is marked seeded.",
            valueFlags: ["--transcript", "--role", "--text", "--text-file", "--model"],
            requiredFlags: ["--transcript", "--role"]),
        .init(
            namespace: "playground", verb: "edit",
            purpose: "Change a turn's text. The turn is marked edited, and a generated turn keeps its first version.",
            valueFlags: ["--transcript", "--turn", "--text", "--text-file"],
            requiredFlags: ["--transcript", "--turn"]),
        .init(
            namespace: "playground", verb: "branch",
            purpose: "Write a new transcript that ends at a turn of this one and names where it came from. The original is never changed.",
            valueFlags: ["--transcript", "--from", "--to"],
            requiredFlags: ["--transcript", "--from", "--to"]),
        .init(
            namespace: "playground", verb: "show",
            purpose: "Print a transcript's turns with their numbers and marks, and check every turn against its digest.",
            valueFlags: ["--transcript"], requiredFlags: ["--transcript"]),

        .init(namespace: "agent", verb: "list", purpose: "List discoverable local agent artifacts and their file digests."),
        .init(namespace: "agent", verb: "inspect", positional: "<path>", purpose: "Inspect a workspace agent artifact before attachment."),
        .init(namespace: "agent", verb: "delete", positional: "<path>", purpose: "Preview deleting an agent no study uses; repeat with its reviewed --artifact-sha256 and --yes to move it into a .trash folder. Refused while any study uses it.",
            booleanFlags: ["--yes"], valueFlags: ["--artifact-sha256"]),
        StudyAgentCreation.spec,
        .init(namespace: "design", verb: "expand", positional: "<name>", purpose: "Preview distinct panel castings as reviewable batch rows without creating studies.", valueFlags: ["--file-sha256", "--casting", "--mode"], requiredFlags: ["--file-sha256", "--casting", "--mode"]),
        .init(namespace: "experiment", verb: "set-pipeline", positional: "<study>", purpose: "Replace or clear a reviewed pipeline declaration without executing it.", valueFlags: ["--file", "--manifest-sha256"], requiredFlags: ["--file", "--manifest-sha256"]),
        .init(namespace: "experiment", verb: "attach-agent", positional: "<name>",
            purpose: "Attach an agent using the reviewed study and artifact file versions; --replace <arm> puts it in place of that attached arm.",
            valueFlags: ["--artifact", "--artifact-sha256", "--manifest-sha256", "--replace"],
            requiredFlags: ["--artifact", "--artifact-sha256", "--manifest-sha256"]),
        .init(namespace: "experiment", verb: "acknowledge-custom-code", positional: "<name>",
            purpose: "Show the custom code (intervention-policy expert providers) a study carries; with --sha256, record that you trust it, so the study can run. The code runs with your permissions; it is not sandboxed.",
            valueFlags: ["--sha256"]),

        .init(namespace: "authoring", verb: "study", positional: "<intent>", purpose: "Emit the study interview for one intent (conceptStudy, agentComparison, or multiAgent): what to ask the researcher, and how the answers become a reviewed study pack. The app uses the same interview."),
        .init(namespace: "experiment", verb: "inspect-artifact", positional: "<path>", purpose: "Inspect a vector pair's exact digests and scientific sidecar before attaching."),
        .init(namespace: "experiment", verb: "attach-artifact", positional: "<study> <concept>", purpose: "Attach reviewed vector bytes through scientific admission, preserving their provenance.",
            valueFlags: ["--artifact", "--artifact-sha256", "--sidecar-sha256", "--manifest-sha256", "--source-concept", "--eval-run"],
            requiredFlags: ["--artifact", "--artifact-sha256", "--sidecar-sha256", "--manifest-sha256"]),
        .init(namespace: "experiment", verb: "import-prompts", positional: "<study>", purpose: "Import full JSONL records into an immutable input version and pin it to the reviewed draft.",
            valueFlags: ["--file", "--manifest-sha256"], requiredFlags: ["--file", "--manifest-sha256"]),
        .init(namespace: "pack", verb: "preview", positional: "<file>", purpose: "Preview a study pack and its file plan without writing; returns reviewSHA256."),
        .init(namespace: "pack", verb: "apply", positional: "<file>", purpose: "Create a draft from the reviewed pack, pin inputs and report remaining verification issues.",
            valueFlags: ["--review-sha256"], requiredFlags: ["--review-sha256"]),
        .init(namespace: "pack", verb: "export", positional: "<study>", purpose: "Export a study pack with text inputs and an explicit list of external artifact dependencies."),

        .init(namespace: "design", verb: "list", purpose: "List the workspace's designs and report unreadable entries."),
        .init(namespace: "design", verb: "inspect", positional: "<name>", purpose: "Read a design and its external file digest for reviewed edits."),
        .init(namespace: "design", verb: "save", positional: "<study>", purpose: "Save a reusable design from a reviewed study, reusing an unchanged lineage match.",
            valueFlags: ["--manifest-sha256", "--name", "--description"], requiredFlags: ["--manifest-sha256"]),
        .init(namespace: "design", verb: "update", positional: "<name>", purpose: "Replace a design's scientific settings from a reviewed source study with matching lineage.",
            valueFlags: ["--study", "--manifest-sha256", "--file-sha256"], requiredFlags: ["--study", "--manifest-sha256", "--file-sha256"]),
        .init(namespace: "design", verb: "instantiate", positional: "<name>", purpose: "Create a draft from a reviewed design and explicit casting JSON file.",
            valueFlags: ["--casting", "--file-sha256", "--study-name"], requiredFlags: ["--casting", "--file-sha256"]),
        .init(namespace: "design", verb: "batch", positional: "<name>", purpose: "Create one draft per reviewed casting row, reporting every success and refusal without submitting.",
            valueFlags: ["--rows", "--file-sha256"], requiredFlags: ["--rows", "--file-sha256"]),
        .init(namespace: "design", verb: "describe", positional: "<name>", purpose: "Save a design description against the reviewed file version.",
            valueFlags: ["--description", "--file-sha256"], requiredFlags: ["--description", "--file-sha256"]),
        .init(namespace: "design", verb: "rename", positional: "<name> <new-name>", purpose: "Preview renaming a template; repeat with its reviewed --file-sha256 and --yes to rename it. Studies created from it are unchanged.",
            booleanFlags: ["--yes"], valueFlags: ["--file-sha256"]),
        .init(namespace: "design", verb: "delete", positional: "<name>", purpose: "Preview deleting a template; repeat with its reviewed --file-sha256 and --yes to move it into templates/.trash-<time>/. Studies created from it are unchanged.",
            booleanFlags: ["--yes"], valueFlags: ["--file-sha256"]),

        // vectors
        .init(
            namespace: "vectors", verb: "compare",
            positional: "<a.safetensors> <b.safetensors>",
            purpose: "Compare two vector artifacts and refuse below the cosine "
                + "threshold.",
            valueFlags: ["--threshold"], acceptsLegacyJSONPath: true),
        .init(
            namespace: "vectors", verb: "backfill-norms",
            positional: "<runDir/name>",
            purpose: "Measure per-layer residual norms for an existing artifact "
                + "into a new artifact, stamped with the current denominator "
                + "convention (the opt-in migration for legacy unstamped "
                + "artifacts).",
            booleanFlags: ["--redenominate"], valueFlags: ["--corpus", "--model"]),
        // Pole mirroring: the OTHER end of a contrastive direction, as an
        // artifact rather than as a negative α. `--concept` is required and
        // enforced in the verb body rather than by the parser, because the
        // refusal has to explain WHY a new name is not optional (two artifacts
        // under one concept name pointing opposite ways) and a bare
        // "missing required flag" would not.
        .init(
            namespace: "vectors", verb: "mirror-poles",
            positional: "<runDir/name>",
            purpose: "Mint the opposite pole of a contrastive direction as a "
                + "new artifact — every layer negated bit-exactly, under a "
                + "required new concept name, with a negatedFrom stamp.",
            valueFlags: ["--concept", "--output-name"],
            requiredFlags: ["--concept"]),

        .init(namespace: "panel", verb: "inspect", positional: "<path>", purpose: "Read a semantic panel and its exact external file digest."),
        .init(namespace: "panel", verb: "import", positional: "<file>", purpose: "Publish reviewed semantic panel JSON as a new immutable input.", valueFlags: ["--file-sha256"], requiredFlags: ["--file-sha256"]),
        // panel — the multi-agent authoring family (open-issues §18). `list`
        // and `check` are the pre-existing read verbs, declared here when the
        // family joined the agent path so `--help` and the reference document
        // can see them; `compile` is the casting verb, and the reason the
        // family moved: `PanelComposition.compileAndPin` was reachable only
        // from the app, so every headless casting was a re-implementation of
        // the compile transform outside the engine.
        .init(
            namespace: "panel", verb: "list",
            purpose: "List this workspace's panel scenarios."),
        .init(
            namespace: "panel", verb: "check", positional: "<path-or-name>",
            purpose: "Validate one panel scenario and report its advisories."),
        .init(
            namespace: "panel", verb: "compile", positional: "<path-or-name>",
            purpose: "Cast a semantic panel's seats and pin the compiled "
                + "scenario into a draft study.",
            valueFlags: [
                "--experiment", "--seat", "--model", "--temperature",
                "--max-tokens", "--file-slug", "--casting", "--file-sha256", "--manifest-sha256",
            ],
            requiredFlags: ["--experiment"]),

        // model — the chat-template CAPABILITY RECORD (2026-09-05): what the
        // pinned template does with a system turn, whether it has a thinking
        // switch, which reasoning-effort levels it reads — derived by render
        // probes, never by a regex over the model id, and kept under
        // prompts/models/ for both engines. `--probe` renders through this
        // Mac's swift-transformers tokenizer (weights-free) and writes the
        // record; without it the verb shows the record, or the id heuristic
        // and says so. Server twin: `steerlab-server model capabilities`;
        // client twin: `steerlab model capabilities|set-capability`.
        .init(namespace: "model", verb: "plan", positional: "<modelID>", purpose: "Inspect the local model cache for a requested revision without downloading or loading weights.", valueFlags: ["--revision"]),
        .init(namespace: "model", verb: "install", positional: "<modelID>", purpose: "Install model files into this Mac's cache and wait for the existing installer to finish; does not load weights.", valueFlags: ["--revision"]),
        .init(
            namespace: "model", verb: "capabilities", positional: "<modelID>",
            purpose: "Show the model's chat-template capability record — or "
                + "with --probe, derive it from the pinned template (system "
                + "role, thinking switch, accepted reasoning-effort levels) and "
                + "write it into the workspace.",
            booleanFlags: ["--probe"], valueFlags: ["--revision"]),
        .init(
            namespace: "model", verb: "set-capability",
            positional: "<modelID> <field> <value>",
            purpose: "Override one detected capability on the record "
                + "(systemRole, thinkingSwitch, thinkOpenInPrompt) with a reason "
                + "that is displayed beside the detected value and stamped into "
                + "runs; \"\" clears the override.",
            valueFlags: ["--revision", "--reason"]),

        .init(namespace: "remote", verb: "science-call", positional: "<operation>", purpose: "Call a catalogued scientific HTTP action with its existing authority and gates.", valueFlags: modelPreparationConnection.union(["--action", "--request"]), requiredFlags: ["--action", "--request"]),
        .init(namespace: "remote", verb: "science-stage", positional: "<server-archive-path>", purpose: "Stage a verified diagnostic execution copy without editing workbench sources.", valueFlags: modelPreparationConnection.union(["--sha256"]), requiredFlags: ["--sha256"]),
        .init(namespace: "remote", verb: "lens-push", positional: "<lensID>", purpose: lensPushPurpose, valueFlags: modelPreparationConnection.union(["--adopt"])),
        .init(namespace: "remote", verb: "lens-status", positional: "<lensID>", purpose: lensStatusPurpose, valueFlags: modelPreparationConnection),
        .init(namespace: "remote", verb: "science-export", positional: "<job-id>", purpose: "Package completed diagnostic output and return its hash for permitted transfer.", valueFlags: modelPreparationConnection),
        .init(namespace: "remote", verb: "science-fetch", positional: "<job-id>", purpose: "Download and verify diagnostic evidence into the captured workspace, retaining local custody.", valueFlags: modelPreparationConnection),
        .init(namespace: "remote", verb: "cleanup-plan", positional: "<job-id>", purpose: "Reverify local custody and review bounded diagnostic output removal.", valueFlags: modelPreparationConnection.union(["--receipt-sha256"]), requiredFlags: ["--receipt-sha256"]),
        .init(namespace: "remote", verb: "cleanup-apply", positional: "<job-id>", purpose: "Reverify custody and apply exactly the reviewed cleanup with explicit confirmation.", booleanFlags: ["--confirm-removal"], valueFlags: modelPreparationConnection.union(["--receipt-sha256", "--plan-sha256"]), requiredFlags: ["--receipt-sha256", "--plan-sha256", "--confirm-removal"]),
        .init(namespace: "remote", verb: "science-plan", positional: "<request.json>", purpose: "Review staged battery or stability inputs and runner resources.", valueFlags: modelPreparationConnection.union(["--gpu-type", "--walltime"])),
        .init(namespace: "remote", verb: "science-submit", positional: "<request.json>", purpose: "Submit the exact reviewed standalone diagnostic; reconnect using remote jobs and logs.", valueFlags: modelPreparationConnection.union(["--plan-sha256", "--gpu-type", "--walltime"]), requiredFlags: ["--plan-sha256"]),
        .init(namespace: "remote", verb: "reconcile", purpose: "Fold all known child records and run the existing merge pass on this endpoint.", valueFlags: modelPreparationConnection),
        .init(namespace: "remote", verb: "recovery", positional: "<job-id>", purpose: "Inspect controller ownership evidence and its external review token.", valueFlags: modelPreparationConnection),
        .init(namespace: "remote", verb: "recover", positional: "<job-id>", purpose: "Attest that the recorded owner exited and request gated recovery.", booleanFlags: ["--confirm-owner-exited"], valueFlags: modelPreparationConnection.union(["--review-token", "--reason"]), requiredFlags: ["--review-token", "--reason", "--confirm-owner-exited"]),
        .init(namespace: "remote", verb: "model-plan", positional: "<modelID>", purpose: "Inspect the selected server cache, installation policy and plan digest without downloading or loading weights.", valueFlags: modelPreparationConnection.union(["--revision"])),
        .init(namespace: "remote", verb: "model-install", positional: "<modelID>", purpose: "Start one durable installation on the reviewed server and return its job ID.", valueFlags: modelPreparationConnection.union(["--revision", "--plan-sha256"]), requiredFlags: ["--plan-sha256"]),
        .init(namespace: "remote", verb: "model-status", positional: "<job-id>", purpose: "Observe the exact model-install job and terminal outcome.", valueFlags: modelPreparationConnection),
        .init(namespace: "remote", verb: "model-cancel", positional: "<job-id>", purpose: "Request cancellation of the exact model-install job, preserving partial cache files.", valueFlags: modelPreparationConnection),
        // remote
        .init(
            namespace: "remote", verb: "capabilities",
            purpose: "Report the paired server's capability snapshot.",
            valueFlags: remoteConnection),
        .init(
            namespace: "remote", verb: "package", positional: "<experiment>",
            purpose: "Build a hash-pinned run bundle locally and print its path.",
            valueFlags: remoteConnection),
        .init(
            namespace: "remote", verb: "upload", positional: "<bundle>",
            purpose: "Upload a run bundle to the server.",
            valueFlags: remoteConnection),
        .init(
            namespace: "remote", verb: "submit-bundle",
            positional: "<server-bundle-path>",
            purpose: "Submit an uploaded bundle as a server job.",
            // `--reread-choices` (with --verb analyze): the analysis reads
            // every stored choice again with the server's current parser.
            booleanFlags: ["--dry-run", "--reread-choices"],
            valueFlags: remoteConnection.union([
                "--bundle", "--verb", "--executor", "--gres", "--walltime",
                "--parallel", "--source",
                // The evaluate subsample, submitted rather than typed
                // locally: the cluster is where a judged evaluate of a large
                // corpus actually runs, so the flags have to reach it through
                // the same channel `--source` does.
                "--sample-per-condition", "--sample-seed",
            ]), requiredFlags: ["--verb"]),
        .init(
            namespace: "remote", verb: "jobs",
            purpose: "List the server's jobs.", valueFlags: remoteConnection),
        .init(
            namespace: "remote", verb: "status", positional: "<job-id>",
            purpose: "Report one job's scheduler view, records written so far, "
                + "and how it ended, then exit; a split run reports each part.",
            valueFlags: remoteConnection),
        .init(
            namespace: "remote", verb: "logs", positional: "<job-id>",
            purpose: "Stream one job's log; with --tail N, print its last N "
                + "lines and those of its own scheduler output, then exit.",
            valueFlags: remoteConnection.union(["--tail"])),
        .init(
            namespace: "remote", verb: "cancel", positional: "<job-id>",
            purpose: "Request cancellation of one job.",
            valueFlags: remoteConnection),
        .init(
            namespace: "remote", verb: "resubmit", positional: "<job-id>",
            purpose: "Resume a checkpointed or cancelled job: the server "
                + "re-submits the job's own rendered sbatch script "
                + "byte-for-byte, optionally under a longer walltime.",
            booleanFlags: ["--retry-refused-walltime"],
            valueFlags: remoteConnection.union(["--walltime"])),
        .init(
            namespace: "remote", verb: "merge", positional: "<job-id>",
            purpose: "Review a split run's merge that is held because its "
                + "shards did not all run under one environment: what differs "
                + "and which conditions each shard ran. Nothing is sent "
                + "without --accept-mixed-environment; with it, the engine "
                + "merges the kept shards and records the difference and the "
                + "acceptance in the run.",
            booleanFlags: ["--accept-mixed-environment"],
            valueFlags: remoteConnection.union(["--review"])),
        .init(
            namespace: "remote", verb: "fetch", positional: "<artifact-path>",
            purpose: "Download one server artifact without importing it.",
            valueFlags: remoteConnection.union(["--path", "--out"]),
            ownsOutFlag: true),
        .init(
            namespace: "remote", verb: "import",
            positional: "<server-evidence-path>",
            purpose: "Download, hash-verify, and import an evidence bundle into "
                + "runs/.",
            valueFlags: remoteConnection.union(["--path", "--out", "--sha256"]),
            ownsOutFlag: true),
        .init(
            namespace: "remote", verb: "import-chain",
            positional: "<pipeline-run-id-or-experiment>",
            purpose: "Import a whole pipeline chain, verifying existing evidence "
                + "without overwriting it.",
            valueFlags: remoteConnection),
        .init(
            namespace: "remote", verb: "variants",
            purpose: "List the server's variant artifacts.",
            valueFlags: remoteConnection),
        .init(
            namespace: "remote", verb: "chat",
            purpose: "Generate one completion through a server-resident variant.",
            booleanFlags: ["--strip"],
            valueFlags: remoteConnection.union([
                "--variant", "--prompt", "--hash", "--max-tokens", "--temperature",
                "--prompt-mode", "--system",
            ]),
            requiredFlags: ["--variant", "--prompt"]),

        // experiment — the lifecycle nineteen (sixteen at step 5, plus the
        // three authoring verbs step 5½ added)
        .init(
            namespace: "experiment", verb: "list",
            purpose: "List this workspace's experiments with their status."),
        .init(
            namespace: "experiment", verb: "manifest", positional: "<name>",
            purpose: "Read the complete manifest and its external file SHA-256 for guarded authoring."),
        .init(
            namespace: "experiment", verb: "create", positional: "<name>",
            purpose: "Create a draft manifest pinned to a model.",
            valueFlags: ["--model", "--revision", "--description"],
            requiredFlags: ["--model"]),
        .init(
            namespace: "experiment", verb: "attach",
            positional: "<name> <concept>…",
            purpose: "Pin each named concept's stimulus hash and extraction "
                + "options.",
            valueFlags: [
                "--method", "--pool-from", "--corpus", "--reference",
                "--project-neutral", ExtractionRendering.declarationFlag,
                ReadingPosition.declarationFlag,
            ]),
        // `attach`'s inverse, and the writer the authoring surface shipped
        // without: every other pin here could be replaced or cleared, and a
        // CONCEPT pin could only ever be ADDED. A draft therefore carried
        // whatever it was first attached with — a mis-pinned concept had to
        // ride along to freeze, and re-pointing one concept across a shelf of
        // drafts was a mechanical edit no command expressed.
        .init(
            namespace: "experiment", verb: "detach",
            positional: "<name> <concept>…",
            purpose: "Remove each named concept's pin from a draft — refused "
                + "while a declaration still names one."),
        // The headless authoring three (WP0 step 5½, punch-list P0-3): pin
        // the measured task, pin the judging instrument, declare an arm.
        .init(
            namespace: "experiment", verb: "pin-prompts",
            positional: "<name> <prompts/…/file.jsonl>",
            purpose: "Pin the measured task-prompt file and its hash "
                + "(\"\" clears the pin)."),
        .init(
            namespace: "experiment", verb: "pin-rubric",
            positional: "<name> <prompts/rubrics/file.md>",
            purpose: "Pin the judging rubric, the judge panel, and the "
                + "evaluation declaration they imply; --judge-pin declares a "
                + "local judge's revision and dtype (repeat per judge).",
            valueFlags: ["--judges", "--judge-pin"]),
        .init(
            namespace: "experiment", verb: "declare-condition",
            positional: "<name> <condition>",
            purpose: "Declare one experimental arm, or the explicit baseline.",
            booleanFlags: ["--baseline"],
            valueFlags: ["--slots", "--band-width", "--alpha-units", "--control"]),
        // Step 7's two authoring additions (punch list #1, P3 + P13): the
        // sweep's selection criterion and the study's outcome instruments
        // were manifest data with no headless authoring path at all, so the
        // sweep silently selected on marker density and a pinned choice task
        // was scored as prose.
        .init(
            namespace: "experiment", verb: "set-sweep-selection",
            positional: "<name>",
            purpose: "Declare the sweep's selection criterion as manifest data.",
            valueFlags: [
                "--objective", "--choice-prompts", "--capability-tolerance",
                "--coherence-floor", "--coherence-ratio", "--coherence-backstop",
                "--control-margin", "--control-apply-to",
                "--control-top-k",
            ]),
        // The grid's other half, and the gap that made the passenger-concept
        // problem possible: `sweep.selection` had a writer, the GRID it
        // selects over had none outside the Optimizations panel. The only
        // headless way to obtain a grid was to `duplicate` a study that had
        // one — which brings the donor's concepts with it.
        //
        // The two verbs split the block cleanly: `set-sweep-selection` owns
        // `sweep.selection` entire, this one owns the axes, the two
        // instrument files, and the per-cell budget. The selection flags are
        // DECLARED here as redirects so typing one lands on a pointer to its
        // owner rather than on a flag list.
        .init(
            namespace: "experiment", verb: "set-sweep-grid",
            positional: "<name>",
            purpose: "Declare the sweep's layer × alpha grid, its instrument "
                + "files, and its per-cell token budget.",
            valueFlags: [
                "--layer-fractions", "--layers", "--alphas", "--dev-prompts",
                "--battery", "--max-tokens",
            ],
            redirectedFlags: Dictionary(
                uniqueKeysWithValues: ExperimentStore.sweepSelectionOwnedFlags
                    .map { ($0, "experiment set-sweep-selection") })),
        // The legal values come from `ExperimentStore.knownOutcomeInstruments`
        // — the SAME constant the 64-refusal prints — so `--help` and the
        // refusal cannot name different vocabularies (gate-5 dry run #2, P3:
        // the help page named none, so the only way to learn the values was
        // to type a wrong one).
        .init(
            namespace: "experiment", verb: "set-instruments",
            positional: "<name> <instrument>[,…]",
            purpose: "Declare which outcome instruments the run measures ("
                + ExperimentStore.knownOutcomeInstruments.joined(separator: ", ")
                + "; \"\" clears the declaration).",
            valueFlags: ["--ordinal-aggregation"]),
        // The generation protocol's writer — the fields the Study Setup
        // panel owned exclusively until now. Field-discovered gap: a
        // stochastic replication arm (N samples × temperature × token
        // budget) could not be authored headlessly, so it was cut from a
        // study design. Same ownership reasoning as the sweep split: the
        // manifest's TOP-LEVEL sampling fields live here; the sweep block's
        // per-cell `--max-tokens` stays on `set-sweep-grid`.
        .init(
            namespace: "experiment", verb: "set-sampling",
            positional: "<name>",
            purpose: "Declare the generation protocol: temperature, token "
                + "budget, prompt mode ("
                + ExperimentStore.knownPromptModes.joined(separator: ", ")
                + "), the stochastic replication policy (samples per "
                + "item × seed policy: "
                + ExperimentStore.knownSeedPolicies.joined(separator: ", ")
                + "), the fixed seed list, and the reasoning protocol (effort "
                + ReasoningEffort.vocabulary.joined(separator: ", ")
                + " × the reasoning block's own token cap; --max-tokens is "
                + "then the answer budget).",
            valueFlags: [
                "--temperature", "--max-tokens", "--prompt-mode",
                "--samples-per-item", "--seed-policy",
                "--reasoning-effort", "--reasoning-max-tokens", "--seeds",
            ]),
        // The legal values come from `ExclusionEngine.ruleVocabulary` — the
        // SAME constant the refusal prints — so `--help` and the refusal
        // cannot name different vocabularies.
        .init(
            namespace: "experiment", verb: "set-exclusions",
            positional: "<name> <rule>[,…]",
            purpose: "Declare the record-exclusion rules analysis applies ("
                + ExclusionEngine.ruleVocabulary.joined(separator: ", ")
                + "; \"\" clears the declaration).",
            valueFlags: ["--endpoint", "--min", "--max"]),
        // The study's system prompt — the deployment frame every arm is read
        // under. Field-discovered gap: writable from the Study Setup panel
        // and nowhere else, so a replication study whose donor carries a
        // judge-persona frame could not be authored headlessly at all.
        //
        // The purpose says what setting one PHYSICALLY DOES, because the
        // delivery route is capability-dependent and a researcher arming a
        // persona has to know which one they get: a family whose chat
        // template has a system role gets a genuine system turn; a family
        // without one (Gemma) gets the same text prepended to the first user
        // turn. Positional text, no `--file`: the manifest holds the frame as
        // text with no path and no pin beside it.
        .init(
            namespace: "experiment", verb: "set-system-prompt",
            positional: "<name> <text>",
            purpose: "Declare the study's system prompt — the deployment "
                + "frame every arm is read under. Inserted as a genuine "
                + "system turn where the model's chat template has a system "
                + "role; prepended to the first user turn where it does not "
                + "(e.g. Gemma-family); prepended to the prompt text under "
                + "rawCompletion. An agent arm reads under its persona then "
                + "this frame. \"\" clears the declaration."),
        // The numeric-endpoint grammar and its registry pin. The legal
        // values are workspace DATA (the registry file), not a compiled
        // vocabulary, so the purpose names the FILE and the refusal — which
        // can read it — names the parsers defined there. There is
        // deliberately no `--registry-hash`: the registry is the authority
        // on which parser version a study preregistered, so the hash is
        // derived at the write and can never be typed.
        .init(
            namespace: "experiment", verb: "set-parser",
            positional: "<name> <parser>",
            purpose: "Declare the numeric-endpoint parser from "
                + ParserRegistry.registryFile
                + " and pin that registry's hash (\"\" clears both)."),
        // The applicability subset the option-consuming instruments read.
        // Vocabulary from the type that owns the field, so `--help` and the
        // refusal cannot name different formats.
        .init(
            namespace: "experiment", verb: "set-instrument-scope",
            positional: "<name> <responseFormat>[,…]",
            purpose: "Declare which response formats the option-consuming "
                + "outcome instruments apply to ("
                + ExperimentStore.knownResponseFormats.joined(separator: ", ")
                + "), pinning the row set they select; \"\" clears the "
                + "declaration."),
        // The J-lens RUN READOUT. This engine never resolves or loads a lens
        // (server-only by rule), so the lens pins are flags — the Python
        // client's `set-jlens-readout --dry-run` prints them, with this exact
        // spelling — and the block, its configuration hash, and its budget
        // price are computed here exactly as that client computes them.
        // None of the pin flags is `requiredFlags`: `""` clears with none.
        .init(
            namespace: "experiment", verb: "set-jlens-readout",
            positional: "<name> <lens-id>",
            purpose: "Declare the study's J-lens run readout: top-k and "
                + "watched-token readings at the chosen layers, pinned to the "
                + "lens named by --lens-sha256, --lens-model, and "
                + "--fitted-layers, and priced against the readout budget at "
                + "the study's token cap. \"\" as the lens id clears it.",
            booleanFlags: ["--no-companion", "--keep-tokens", "--dry-run"],
            valueFlags: [
                "--lens-sha256", "--lens-model", "--fitted-layers", "--layers",
                "--top-k", "--top-k-layers", "--watchlist", "--qualification",
                "--tokenizer-hash", "--max-armed-layers", "--max-observations",
                "--max-trace-bytes", "--max-full-vocab-projections",
            ]),
        // The study's PROMPT READING (issue #6): how the PYTHON engine reads
        // its prompts. This engine reads in its own native steps and only
        // advises, but it authors and freezes the declaration exactly as the
        // Python client does (`PromptReading`), with the same flags.
        .init(
            namespace: "experiment", verb: "set-prompt-reading",
            positional: "<name>",
            purpose: "Declare how the Python engine reads this study's "
                + "prompts: --single-pass reads every prompt in one pass; "
                + "--chunk-tokens N --above-tokens M reads a prompt longer "
                + "than the larger of the two in chunks of N tokens. The "
                + "declaration is frozen with the study, and every job a "
                + "submission starts reads its prompts this way. --clear "
                + "removes it, and the engine's device default applies again.",
            booleanFlags: ["--single-pass", "--clear", "--dry-run"],
            valueFlags: ["--chunk-tokens", "--above-tokens"]),
        // The EVALUATION SAMPLING DESIGN (review round 12, finding 4). A verb
        // for the same reason as the two above: not a field assignment. It
        // takes the design a power computation produced — a per-condition
        // size and the seed that draws it — and DERIVES the draw rule from
        // `EvaluateSubsample.rule`, so `rule` can no more be typed here than
        // a registry hash can.
        .init(
            namespace: "experiment", verb: "set-evaluation-sampling",
            positional: "<name> <n> <seed>",
            purpose: "Declare the evaluate subsample this study "
                + "preregistered — n records per condition and the seed that "
                + "draws them — so the design travels in the manifest and "
                + "lands in every run's snapshot. evaluate then needs no "
                + "flags, and a flag that disagrees with the declaration "
                + "refuses. \"\" clears the declaration."),
        // The study's PRIMARY OUTCOME: which outcome leads every results
        // summary. The legal values depend on the study's own settings (its
        // instruments, concepts, judges, and so on), so the purpose says
        // what the verb does and the refusal, which can read the study,
        // lists the outcomes it can produce.
        .init(
            namespace: "experiment", verb: "set-primary-outcome",
            positional: "<name> <outcome>",
            purpose: "Declare the outcome this study is about, so every "
                + "results summary leads with it and says it was declared "
                + "by the researcher. An outcome the study's settings "
                + "cannot produce is refused, with the list of the ones "
                + "they can. \"\" clears the declaration; summaries then "
                + "lead by the default order."),
        // The model commit a draft resolves to. Same purpose line as the
        // Python client's verb of the same name.
        .init(
            namespace: "experiment", verb: "pin-revision",
            positional: "<name> <revision>",
            purpose: "Pin the model revision a draft study resolves to, in "
                + "place of any it already names. \"\" clears the pin."),
        .init(
            namespace: "experiment", verb: "set-style-taxonomy",
            positional: "<name> <prompts/taxonomies/file.json>",
            purpose: "Pin the reasoning-style taxonomy and its hash."),
        .init(
            namespace: "experiment", verb: "verify", positional: "<name>",
            purpose: "Re-check every pinned input against the file bytes on "
                + "disk."),
        .init(
            namespace: "experiment", verb: "freeze", positional: "<name>",
            purpose: "Freeze the manifest one-way, after the evidence gates "
                + "pass.",
            booleanFlags: ["--force"], valueFlags: ["--run-substrate"]),
        .init(
            namespace: "experiment", verb: "duplicate",
            positional: "<name> <new-name>",
            purpose: "Copy a manifest into a new draft — how a frozen study is "
                + "iterated."),
        .init(
            namespace: "experiment", verb: "rename",
            positional: "<name> <new-name>",
            purpose: "Preview renaming a draft study; repeat with its reviewed "
                + "--manifest-sha256 and --yes to rename it. Runs keep the name "
                + "they recorded.",
            booleanFlags: ["--yes"], valueFlags: ["--manifest-sha256"]),
        .init(
            namespace: "experiment", verb: "delete", positional: "<name>",
            purpose: "Preview deleting a draft study; repeat with its reviewed "
                + "--manifest-sha256 and --yes to move it into "
                + "experiments/.trash-<time>/. Nothing in runs/ changes.",
            booleanFlags: ["--yes"], valueFlags: ["--manifest-sha256"]),
        .init(
            namespace: "experiment", verb: "extract", positional: "<name>",
            purpose: "Derive the manifest's concept vectors on this engine."),
        .init(
            namespace: "experiment", verb: "extract-stability", positional: "<name> <concept>",
            purpose: "Diagnose row/order sensitivity of a contrastive extraction; writes diagnostics without changing the study. Defaults: 32 resamples, fraction 0.5, seed 0, 8 order shuffles.",
            valueFlags: ["--resamples", "--fraction", "--seed", "--order-shuffles"]),
        .init(
            namespace: "experiment", verb: "validate", positional: "<name>",
            purpose: "Score each vector on its held-out probe and report "
                + "cross-concept similarity."),
        .init(
            namespace: "experiment", verb: "sweep", positional: "<name>",
            purpose: "Sweep layer × alpha on the dev split and record a "
                + "recommendation per concept."),
        .init(
            namespace: "experiment", verb: "run", positional: "<name>",
            purpose: "Generate the measured run for every declared condition.",
            valueFlags: ["--prompts"]),
        .init(
            namespace: "experiment", verb: "analyze", positional: "<name>",
            purpose: "Compute paired effect sizes from a completed run (the "
                + "newest, unless --run names another) into a fresh run directory.",
            // `--reread-choices` reads every stored choice again with the
            // current choice parser, for this analysis only; the run is
            // never changed (`ChoiceReread`). `--run` names the run, as
            // `results check-choices` prints it.
            booleanFlags: ["--allow-unverified-epoch", "--reread-choices"],
            valueFlags: ["--run"]),
        .init(
            namespace: "experiment", verb: "rescore-style", positional: "<name>",
            purpose: "Re-score reasoning style over a completed run into a "
                + "fresh run directory.",
            booleanFlags: ["--allow-unverified-epoch"], valueFlags: ["--run"]),
        .init(
            namespace: "experiment", verb: "evaluate", positional: "<name>",
            purpose: "Judge a completed run with the pinned rubric and judges.",
            booleanFlags: ["--allow-unverified-epoch"],
            // `--sample-per-condition n` + `--sample-seed s` code a seeded,
            // stratified SUBSAMPLE of the source run instead of all of it
            // (2026-08-29) — the preregistered design a power computation
            // produces. Both or neither: either half alone refuses at 64,
            // because a subsample nobody can redraw is not evidence and a
            // seed with no size stamps a coding it did not shape.
            valueFlags: [
                "--run", "--sample-per-condition", "--sample-seed",
            ]),
        .init(
            namespace: "experiment", verb: "promote",
            positional: "<name> <concept>",
            purpose: "Mint a variant artifact from the sweep-selected cell, "
                + "with its birth certificate.",
            valueFlags: ["--agent-name", "--cell", "--reason"]),
        .init(
            namespace: "experiment", verb: "confirm", positional: "<name>",
            purpose: "Expand a perturbation policy around a promoted agent "
                + "into hashed conditions.",
            booleanFlags: ["--no-control"], valueFlags: ["--agent", "--deltas"],
            requiredFlags: ["--agent"]),

        // install — the shipped binary talking about itself (step 12). These
        // three are the only verbs that answer questions a caller has BEFORE
        // it trusts the install: which build is this, is the tree intact, and
        // will a GPU verb find its shaders. `version` also says whether a
        // newer release is out (public issue #5).
        .init(
            namespace: "install", verb: "version",
            purpose: "Report this build's version, where it is installed, every SteerLab.app "
                + "found on this Mac, and whether a newer release is out. Asks GitHub at most "
                + "once a day, only while the app's automatic update checks are on; --check "
                + "asks once now.",
            booleanFlags: ["--check"]),
        .init(
            namespace: "install", verb: "stamp",
            purpose: "Hash the installed tree into its resource manifest.",
            valueFlags: ["--revision", "--root"]),
        .init(
            namespace: "install", verb: "verify",
            purpose: "Check the installed tree against its resource manifest.",
            booleanFlags: ["--gpu"], valueFlags: ["--root"]),
        // Putting this app's command line on PATH (2026-10-21), so a coding
        // assistant's next session finds it without the copied handoff.
        .init(
            namespace: "install", verb: "link",
            purpose: "Link ~/.local/bin/steerlab-cli to this app's command line, "
                + "so a coding assistant finds it on PATH.",
            booleanFlags: ["--replace"], valueFlags: ["--directory"]),
        // Updating this SteerLab.app from its own command line (public issue
        // #5), in two steps like `setup plan` / `setup apply`: a plan that
        // downloads nothing but the release lookup, and an install that takes
        // the plan's digest and the researcher's approval.
        .init(
            namespace: "install", verb: "update-plan",
            purpose: "Review an update of the SteerLab.app this command line belongs to: "
                + "the release, the file and where its checksum comes from, what is checked, "
                + "where the new copy goes, and what happens to the current one. Downloads "
                + "nothing but the release lookup."),
        .init(
            namespace: "install", verb: "update",
            purpose: "Install the reviewed update with the app's own installer: download, "
                + "check the checksum, signature, notarization, and version, then put the new "
                + "copy in place and keep the current one beside it. Refuses if the plan "
                + "changed, while SteerLab is open, or while another steerlab-cli runs from "
                + "this copy.",
            booleanFlags: ["--yes"], valueFlags: ["--expect"],
            requiredFlags: ["--expect", "--yes"]),

        // authoring — the generation-prompt emitter. A family of its own
        // rather than an `experiment` verb because it takes NO experiment: it
        // answers "this study is missing X; what do I ask an LLM for", which
        // is a question about a KIND of data, not about a manifest. Nothing
        // here writes anything into the workspace — the emitter is never the
        // acceptor, and installing generated data is a separate, reviewed act.
        .init(
            namespace: "authoring", verb: "prompt",
            positional: "<kind>",
            purpose: "Emit the generation prompt for one kind of missing "
                + "study data, with its audit battery as numbers.",
            valueFlags: Set(
                AuthoringPrompts.kinds.flatMap { $0.parameters.map(\.flag) }),
            ownsOutFlag: true),

        // docs — the generator behind the reference document's marked regions
        // (step 11). It reads the same table `--help` renders.
        .init(
            namespace: "docs", verb: "cli-reference",
            purpose: "Regenerate this engine's marked regions in "
                + "docs/CLI-REFERENCE.md, or check them for drift.",
            booleanFlags: ["--check", "--write"], valueFlags: ["--path"]),
    ]

    private static let specsByLabel: [String: ExperimentCLIVerbSpec] = Dictionary(
        specs.map { ($0.label, $0) }, uniquingKeysWith: { a, _ in a })

    /// The spec for a verb, or nil when the verb is not one we declare — an
    /// unknown sub-verb, which the dispatch itself answers with its own verb
    /// list. Flag checking is skipped there on purpose: telling someone their
    /// flag is wrong on a verb that does not exist is the less useful of the
    /// two messages.
    ///
    /// A family that declares a BARE verb (`init`) resolves to it whatever the
    /// first argument is — the family takes no sub-verb, so a leading word is a
    /// stray POSITIONAL and the verb's own `usage:` line is the right answer to
    /// it, not "unknown sub-verb". Every other family behaves exactly as
    /// before.
    public static func spec(namespace: String, verb: String?) -> ExperimentCLIVerbSpec? {
        if let bare = bareSpec(namespace: namespace) { return bare }
        guard let verb else { return nil }
        return specsByLabel["\(namespace) \(verb)"]
    }

    /// The family's sub-verb-less spec, when it declares one. Unambiguous by
    /// construction: a bare spec's label IS its family name, and no two-word
    /// verb can collide with it.
    public static func bareSpec(namespace: String) -> ExperimentCLIVerbSpec? {
        guard let spec = specsByLabel[namespace], spec.verb.isEmpty else {
            return nil
        }
        return spec
    }

    /// Parse one invocation's arguments (everything AFTER the namespace).
    ///
    /// Throws `ExperimentCLIUsageError` for an undeclared flag and nothing
    /// else — a missing positional or a bad flag VALUE stays the verb's own
    /// refusal, so its long-standing `usage:` prose is untouched.
    public static func parse(
        namespace: String, _ args: [String]
    ) throws -> ExperimentCLIInvocation {
        // A bare-verb family has no sub-verb to read: the whole argument list
        // belongs to the one verb.
        let verb =
            bareSpec(namespace: namespace) != nil
            ? nil : args.first.flatMap { $0.hasPrefix("--") ? nil : $0 }

        // `--help` is answered BEFORE anything else is validated, including
        // the verb's own positional requirements: a caller asking what the
        // arguments are must not have to supply them first. It runs nothing,
        // so it can never be the flag that mutates a manifest.
        if args.contains(helpFlag) {
            return ExperimentCLIInvocation(
                namespace: namespace,
                verb: spec(namespace: namespace, verb: verb) == nil ? nil : verb,
                args: verb.map { [$0] } ?? [], json: args.contains(jsonFlag),
                help: true)
        }

        guard let spec = spec(namespace: namespace, verb: verb) else {
            // Unknown or absent sub-verb: keep the arguments intact so the
            // dispatch prints the verb list it always printed, but still
            // honour a bare `--json` so a machine caller gets a document
            // back on the one path it cannot parse (audit §2.2).
            return ExperimentCLIInvocation(
                namespace: namespace, verb: verb, args: args,
                json: args.contains(jsonFlag))
        }

        // A bare-verb spec contributes no sub-verb token, so its dispatch sees
        // its own flags and nothing else.
        var kept: [String] = spec.verb.isEmpty ? [] : [spec.verb]
        var json = false
        var outPath: String?
        var deprecations: [String] = []
        // Two-word verbs start after the sub-verb token; a bare verb's first
        // argument is already its own.
        var index = spec.verb.isEmpty ? 0 : 1

        while index < args.count {
            let token = args[index]
            guard token.hasPrefix("--") else {
                kept.append(token)
                index += 1
                continue
            }
            let next = index + 1 < args.count ? args[index + 1] : nil

            if token == jsonFlag {
                // The historical file form: `--json <path>` on a verb that
                // had it. Left in `kept` so the verb's own reader still finds
                // it, and warned about once.
                if spec.acceptsLegacyJSONPath, let next, !next.hasPrefix("--") {
                    deprecations.append(
                        "warning: `--json <path>` is deprecated on "
                            + "\(namespace) \(spec.verb) — use `--out \(next)`; "
                            + "`--json` alone now means machine output")
                    kept.append(token)
                    kept.append(next)
                    index += 2
                    continue
                }
                json = true
                index += 1
                continue
            }

            if token == outFlag, !spec.ownsOutFlag {
                // `--out` is a declared value flag like any other, so it
                // refuses through the SAME missing-value mechanism (review
                // round 10, finding 5) rather than a bespoke sentence. It
                // kept its own before that mechanism existed. Its CONDITION is
                // deliberately stricter than the general one: the envelope's
                // destination is a file path this parser writes to, so any
                // flag-shaped token there is refused rather than taken at its
                // word.
                guard let next, !next.hasPrefix("--") else {
                    throw missingValueError(
                        flag: token, next: next, spec: spec)
                }
                outPath = next
                index += 2
                continue
            }

            if spec.booleanFlags.contains(token) {
                kept.append(token)
                index += 1
                continue
            }

            if spec.valueFlags.contains(token) {
                // A declared value flag with NO value is a malformed
                // invocation, refused here (review round 10, finding 5).
                //
                // This used to be left to the verb "which already answers with
                // `usage:`" — and the verbs that read their flags through the
                // strict reader do. The verbs that read through the tolerant
                // `flag()` helper see nil instead and fall back to a DEFAULT:
                // `experiment set-sampling <name> --temperature` wrote the
                // sampling protocol at defaults and reported success, which is
                // the flag-that-exits-0-having-done-nothing class this parser
                // exists to close. Refusing at the shared preprocessor fixes it
                // for every verb at once and cannot be forgotten by a new one.
                //
                // TWO shapes are missing values, and only two:
                //   * end of args — `--temperature` was the last token;
                //   * the next token is another DECLARED flag of this verb —
                //     `--temperature --json` ate `--json` as the temperature.
                // Everything else parses, deliberately: an explicit empty
                // token (`--description ""`) is a VALUE, and several verbs
                // accept it as their clear affordance, so it must reach them.
                // A next token that merely looks flag-shaped but is NOT this
                // verb's flag also parses — it is a value the verb will judge
                // (and an undeclared flag typed in a value slot is the value
                // the caller typed, not a flag we may reinterpret).
                guard let next, !isDeclaredFlag(next, spec: spec) else {
                    throw missingValueError(
                        flag: token, next: next, spec: spec)
                }
                kept.append(token)
                kept.append(next)
                index += 2
                continue
            }

            throw ExperimentCLIUsageError(
                flag: token, verb: spec.label,
                declaredFlags: spec.declaredFlags,
                ownedBy: spec.redirectedFlags[token])
        }

        return ExperimentCLIInvocation(
            namespace: namespace, verb: spec.verb.isEmpty ? nil : spec.verb,
            args: kept, json: json, outPath: outPath, deprecations: deprecations)
    }

    /// Whether a token is one of THIS verb's flags — the vocabulary the
    /// missing-value check consults so it can tell `--temperature --json`
    /// (a swallowed flag) from `--temperature --2` (an odd but genuine value).
    ///
    /// `declaredFlags` is the whole surface: the verb's own boolean and value
    /// flags plus the shared `--help`/`--json`/`--out`, which is exactly the
    /// set this loop would otherwise have consumed as flags one token later.
    static func isDeclaredFlag(
        _ token: String, spec: ExperimentCLIVerbSpec
    ) -> Bool {
        token.hasPrefix("--") && spec.declaredFlags.contains(token)
    }

    /// THE missing-value refusal, so `--out` and every other declared value
    /// flag answer the same event with the same sentence. `next` is the token
    /// that stood where the value should have been, or nil at end-of-args.
    static func missingValueError(
        flag: String, next: String?, spec: ExperimentCLIVerbSpec
    ) -> ExperimentCLIUsageError {
        ExperimentCLIUsageError(
            flag: flag, verb: spec.label, declaredFlags: spec.declaredFlags,
            expectedValue: CLIFlagVocabulary.metavar(flag, verb: spec.label),
            followedBy: next,
            usage: ExperimentCLIHelp.synopsis(spec))
    }
}
