import CryptoKit
import Foundation
import Synchronization

/// Chat-template capabilities DERIVED from the pinned template, recorded per
/// model (2026-09-05). Server twin: `experiment/model_capabilities.py`.
///
/// Until this type, every family rule the renderers branched on was a
/// substring test on the model id: `"qwen"` meant "has a thinking mode and
/// reads `reasoning_effort`", `"gemma"` meant "no system role". Two of those
/// were false in ways a frozen manifest could not see — Qwen/Qwen3-14B's
/// template reads `enable_thinking` but IGNORES `reasoning_effort`, so a
/// study declaring `medium` ran at the template's default while its manifest
/// asserted medium. The capabilities are now PROBED: the engine's own
/// renderer is asked, once per (model id, revision), what the template
/// actually does, and the answer is a hashed JSON record in the workspace
/// (`prompts/models/<owner>--<repo>@<revision>.json`) that every gate,
/// renderer, run stamp and preregistration reads.
///
/// This is the EFFECTIVE view — the probe's `detected` facts with the human
/// `overrides` applied — plus the provenance every consumer stamps or
/// displays. ``Record`` is the on-disk / wire form, which keeps the two
/// blocks apart; ``ModelCapabilitiesProbe`` derives a record from a
/// renderer; ``ModelCapabilitiesStore`` reads, writes and ensures records in
/// a workspace.
///
/// THE FALLBACK. With no tokenizer to probe (a gate before the model was
/// ever installed, a test double) the old id heuristics still answer, as a
/// record whose ``source`` is `heuristic` and whose ``advisories`` say so —
/// never as something a reader could mistake for a probed fact.
public struct ModelCapabilities: Sendable, Equatable {

    public static let schemaVersion = 1
    /// Where a workspace keeps its records — under `prompts/` because a
    /// record is recipe-side data (git-tracked, hashed, shared by both
    /// engines), not a run output.
    public static let directory = "prompts/models"
    /// The reasoning-effort levels the probe tries, in the fixed cross-engine
    /// order. Server twin: `model_capabilities.EFFORT_CANDIDATES`.
    public static let effortCandidates = ["low", "medium", "high", "xhigh"]
    /// The value no template accepts, used to settle whether
    /// `reasoning_effort` is read at all before any real candidate is judged.
    public static let effortProbeValue = "steerlab-probe-effort"
    /// Probe texts: single ASCII words no template transforms.
    public static let probeUserText = "steerlab-probe-user"
    public static let probeSystemText = "steerlab-probe-system"
    public static let probeReasoningText = "steerlab-probe-reasoning"
    public static let probeAnswerText = "steerlab-probe-answer"
    /// The template variable a chat template reads today's date from when it
    /// reads one at all, and the value no template writes on its own.
    public static let clockVariableName = "current_date"
    public static let clockProbeValue = "steerlab-probe-date"
    public static let thinkOpenToken = "<think>"
    public static let thinkCloseToken = "</think>"

    public enum SystemRole: String, Sendable, CaseIterable {
        case systemTurn, foldedIntoUser, unsupported
    }

    public enum ThinkingSwitch: String, Sendable, CaseIterable {
        case supported, unsupported
    }

    public enum EffortVerdict: String, Sendable, CaseIterable {
        case accepted, rejected, ignored
        /// A heuristic record's verdict on a level it never probed but the
        /// old id rule assumed — allowed by the gates with an advisory.
        case assumed
    }

    public enum Source: String, Sendable {
        case probe, heuristic
    }

    /// One human override: the value, why, and when. Displayed beside the
    /// detected value and stamped into runs — never silent.
    public struct Override: Sendable, Equatable {
        public var value: OverrideValue
        public var reason: String
        public var setAt: String

        public init(value: OverrideValue, reason: String, setAt: String) {
            self.value = value
            self.reason = reason
            self.setAt = setAt
        }
    }

    public enum OverrideValue: Sendable, Equatable {
        case string(String)
        case boolean(Bool)

        public var any: Any {
            switch self {
            case .string(let text): text
            case .boolean(let flag): flag
            }
        }

        public var description: String {
            switch self {
            case .string(let text): text
            case .boolean(let flag): flag ? "True" : "False"
            }
        }
    }

    /// The fields a human may override, each with the closed vocabulary its
    /// value must come from (nil = a boolean).
    public static let overridableFields: [String: [String]?] = [
        "systemRole": SystemRole.allCases.map(\.rawValue),
        "thinkingSwitch": ThinkingSwitch.allCases.map(\.rawValue),
        "thinkOpenInPrompt": nil,
    ]

    public struct ThinkTokens: Sendable, Equatable {
        public var open: Int?
        public var close: Int?
        public init(open: Int?, close: Int?) {
            self.open = open
            self.close = close
        }
    }

    /// How a template separates an assistant turn's reasoning from its answer
    /// when it writes them as SEPARATE MESSAGES rather than inside `<think>`
    /// tags (Muse Glimmer 1.5): the three marker tokens, the two message
    /// headers, and the markers' single-token ids. The Mac only carries this
    /// (parse, re-emit, display): the decode that reads it is the Python
    /// engine's `reasoning_channel`, because the Mac has no implementation
    /// of such a model. Server twin: the record's `reasoningChannel` block.
    public struct ReasoningChannel: Sendable, Equatable {
        public var start: String
        public var message: String
        public var endOfMessage: String
        public var reasoningHeader: String
        public var answerHeader: String
        public var startTokenID: Int?
        public var messageTokenID: Int?
        public var endOfMessageTokenID: Int?

        public init(
            start: String, message: String, endOfMessage: String,
            reasoningHeader: String, answerHeader: String, startTokenID: Int? = nil,
            messageTokenID: Int? = nil, endOfMessageTokenID: Int? = nil
        ) {
            self.start = start
            self.message = message
            self.endOfMessage = endOfMessage
            self.reasoningHeader = reasoningHeader
            self.answerHeader = answerHeader
            self.startTokenID = startTokenID
            self.messageTokenID = messageTokenID
            self.endOfMessageTokenID = endOfMessageTokenID
        }

        public var jsonObject: [String: Any] {
            [
                "start": start,
                "message": message,
                "endOfMessage": endOfMessage,
                "reasoningHeader": reasoningHeader,
                "answerHeader": answerHeader,
                "tokenIDs": [
                    "start": startTokenID ?? NSNull(),
                    "message": messageTokenID ?? NSNull(),
                    "endOfMessage": endOfMessageTokenID ?? NSNull(),
                ] as [String: Any],
            ]
        }

        static func parse(_ raw: Any) throws -> ReasoningChannel {
            guard let object = raw as? [String: Any] else {
                throw RecordError("detected.reasoningChannel must be an object")
            }
            func text(_ key: String) throws -> String {
                guard let value = object[key] as? String, !value.isEmpty else {
                    throw RecordError(
                        "detected.reasoningChannel.\(key) must be a non-empty string")
                }
                return value
            }
            guard let ids = object["tokenIDs"] as? [String: Any] else {
                throw RecordError(
                    "detected.reasoningChannel.tokenIDs must hold an integer or null "
                        + "for start, message and endOfMessage")
            }
            func id(_ key: String) throws -> Int? {
                guard let value = ids[key], !(value is NSNull) else { return nil }
                guard let number = value as? NSNumber,
                    CFGetTypeID(number) != CFBooleanGetTypeID(),
                    let integer = value as? Int
                else {
                    throw RecordError(
                        "detected.reasoningChannel.tokenIDs must hold an integer or "
                            + "null for start, message and endOfMessage")
                }
                return integer
            }
            return ReasoningChannel(
                start: try text("start"), message: try text("message"),
                endOfMessage: try text("endOfMessage"),
                reasoningHeader: try text("reasoningHeader"),
                answerHeader: try text("answerHeader"), startTokenID: try id("start"),
                messageTokenID: try id("message"),
                endOfMessageTokenID: try id("endOfMessage"))
        }
    }

    /// The clock a template reads: the variable's name, and whether rendering
    /// it empty writes no date. Server twin: the record's `clockVariable`.
    public struct ClockVariable: Sendable, Equatable {
        public var name: String
        public var emptyOmits: Bool

        public init(name: String, emptyOmits: Bool) {
            self.name = name
            self.emptyOmits = emptyOmits
        }

        public var jsonObject: [String: Any] {
            ["name": name, "emptyOmits": emptyOmits]
        }

        static func parse(_ raw: Any) throws -> ClockVariable {
            guard let object = raw as? [String: Any],
                let name = object["name"] as? String, !name.isEmpty,
                let flag = object["emptyOmits"] as? NSNumber,
                CFGetTypeID(flag) == CFBooleanGetTypeID()
            else {
                throw RecordError(
                    "detected.clockVariable must be an object with a name and a "
                        + "boolean emptyOmits")
            }
            return ClockVariable(name: name, emptyOmits: flag.boolValue)
        }
    }

    public struct Architecture: Sendable, Equatable {
        public var layerCount: Int?
        public var hiddenSize: Int?
        public var layerTypes: [String]?
        public init(layerCount: Int?, hiddenSize: Int?, layerTypes: [String]?) {
            self.layerCount = layerCount
            self.hiddenSize = hiddenSize
            self.layerTypes = layerTypes
        }
    }

    /// What the probe found. Never hand-edited: a human's disagreement is an
    /// override, displayed beside it.
    public struct Detected: Sendable, Equatable {
        public var systemRole: SystemRole
        public var systemRoleDetail: String?
        public var foldSeparator: String?
        public var thinkingSwitch: ThinkingSwitch
        public var thinkOpenInPrompt: Bool?
        public var effortVariableRead: Bool?
        public var effortLevels: [String: EffortVerdict]?
        public var thinkTokens: ThinkTokens
        public var architecture: Architecture?
        /// Optional record keys (2026-12-18): written only when the probe
        /// found them, so every record without them keeps its bytes and hash.
        public var reasoningChannel: ReasoningChannel?
        public var clockVariable: ClockVariable?

        public init(
            systemRole: SystemRole, systemRoleDetail: String? = nil,
            foldSeparator: String? = nil, thinkingSwitch: ThinkingSwitch,
            thinkOpenInPrompt: Bool? = nil, effortVariableRead: Bool? = nil,
            effortLevels: [String: EffortVerdict]? = nil,
            thinkTokens: ThinkTokens = .init(open: nil, close: nil),
            architecture: Architecture? = nil,
            reasoningChannel: ReasoningChannel? = nil,
            clockVariable: ClockVariable? = nil
        ) {
            self.reasoningChannel = reasoningChannel
            self.clockVariable = clockVariable
            self.systemRole = systemRole
            self.systemRoleDetail = systemRoleDetail
            self.foldSeparator = foldSeparator
            self.thinkingSwitch = thinkingSwitch
            self.thinkOpenInPrompt = thinkOpenInPrompt
            self.effortVariableRead = effortVariableRead
            self.effortLevels = effortLevels
            self.thinkTokens = thinkTokens
            self.architecture = architecture
        }

        public var jsonObject: [String: Any] {
            var levels: Any = NSNull()
            if let effortLevels {
                levels = effortLevels.mapValues { $0.rawValue }
            }
            var architectureObject: Any = NSNull()
            if let architecture {
                architectureObject = [
                    "layerCount": architecture.layerCount ?? NSNull(),
                    "hiddenSize": architecture.hiddenSize ?? NSNull(),
                    "layerTypes": architecture.layerTypes ?? NSNull(),
                ] as [String: Any]
            }
            var object: [String: Any] = [
                "systemRole": systemRole.rawValue,
                "systemRoleDetail": systemRoleDetail ?? NSNull(),
                "foldSeparator": foldSeparator ?? NSNull(),
                "thinkingSwitch": thinkingSwitch.rawValue,
                "thinkOpenInPrompt": thinkOpenInPrompt ?? NSNull(),
                "effortVariableRead": effortVariableRead ?? NSNull(),
                "effortLevels": levels,
                "thinkTokens": [
                    "open": thinkTokens.open ?? NSNull(),
                    "close": thinkTokens.close ?? NSNull(),
                ] as [String: Any],
                "architecture": architectureObject,
            ]
            // Absent, never null: a null would change the canonical bytes of
            // every record that has neither.
            if let reasoningChannel { object["reasoningChannel"] = reasoningChannel.jsonObject }
            if let clockVariable { object["clockVariable"] = clockVariable.jsonObject }
            return object
        }

        public static func parse(_ object: [String: Any]) throws -> Detected {
            guard let roleText = object["systemRole"] as? String,
                let role = SystemRole(rawValue: roleText)
            else {
                throw RecordError("detected.systemRole must be one of "
                    + SystemRole.allCases.map(\.rawValue).joined(separator: ", "))
            }
            guard let switchText = object["thinkingSwitch"] as? String,
                let thinkingSwitch = ThinkingSwitch(rawValue: switchText)
            else {
                throw RecordError("detected.thinkingSwitch must be supported or unsupported")
            }
            var levels: [String: EffortVerdict]?
            if let raw = object["effortLevels"], !(raw is NSNull) {
                guard let map = raw as? [String: String] else {
                    throw RecordError("detected.effortLevels must be an object or null")
                }
                var parsed: [String: EffortVerdict] = [:]
                for (key, value) in map {
                    guard ModelCapabilities.effortCandidates.contains(key),
                        let verdict = EffortVerdict(rawValue: value)
                    else {
                        throw RecordError(
                            "detected.effortLevels.\(key)=\(value) is not a probe "
                                + "candidate with a known verdict")
                    }
                    parsed[key] = verdict
                }
                levels = parsed
            }
            let tokens = object["thinkTokens"] as? [String: Any] ?? [:]
            var architecture: Architecture?
            if let block = object["architecture"] as? [String: Any] {
                architecture = Architecture(
                    layerCount: block["layerCount"] as? Int,
                    hiddenSize: block["hiddenSize"] as? Int,
                    layerTypes: block["layerTypes"] as? [String])
            }
            return Detected(
                systemRole: role,
                systemRoleDetail: object["systemRoleDetail"] as? String,
                foldSeparator: object["foldSeparator"] as? String,
                thinkingSwitch: thinkingSwitch,
                thinkOpenInPrompt: object["thinkOpenInPrompt"] as? Bool,
                effortVariableRead: object["effortVariableRead"] as? Bool,
                effortLevels: levels,
                thinkTokens: ThinkTokens(
                    open: tokens["open"] as? Int, close: tokens["close"] as? Int),
                architecture: architecture,
                reasoningChannel: try object["reasoningChannel"].map(ReasoningChannel.parse),
                clockVariable: try object["clockVariable"].map(ClockVariable.parse))
        }
    }

    public struct ProbedBy: Sendable, Equatable {
        public var engine: String
        public var version: String
        public var at: String
        public init(engine: String, version: String, at: String) {
            self.engine = engine
            self.version = version
            self.at = at
        }
    }

    public struct TemplateHashes: Sendable, Equatable {
        public var sha256: String?
        public var tokenizerConfigSha256: String?
        public init(sha256: String?, tokenizerConfigSha256: String?) {
            self.sha256 = sha256
            self.tokenizerConfigSha256 = tokenizerConfigSha256
        }
    }

    /// A malformed record, or a verb argument the record cannot take.
    public struct RecordError: Error, CustomStringConvertible {
        public let description: String
        public init(_ description: String) { self.description = description }
    }

    // MARK: - The record (on-disk / wire form)

    /// The record as the JSON schema pins it
    /// (`Tests/Fixtures/cross-engine/model-capabilities.schema.json`).
    /// `recordHash` is sha256 over the canonical JSON of every other key.
    public struct Record: Sendable, Equatable {
        public var modelID: String
        public var revision: String?
        public var source: Source
        public var probedBy: ProbedBy?
        public var template: TemplateHashes?
        public var detected: Detected
        public var overrides: [String: Override]
        public var advisories: [String]

        public init(
            modelID: String, revision: String?, source: Source,
            probedBy: ProbedBy?, template: TemplateHashes?, detected: Detected,
            overrides: [String: Override] = [:], advisories: [String] = []
        ) {
            self.modelID = modelID
            self.revision = revision
            self.source = source
            self.probedBy = probedBy
            self.template = template
            self.detected = detected
            self.overrides = overrides
            self.advisories = advisories
        }

        /// Everything but `recordHash`.
        public var canonicalPayload: [String: Any] {
            var probed: Any = NSNull()
            if let probedBy {
                probed = ["engine": probedBy.engine, "version": probedBy.version,
                          "at": probedBy.at] as [String: Any]
            }
            var templateObject: Any = NSNull()
            if let template {
                templateObject = [
                    "sha256": template.sha256 ?? NSNull(),
                    "tokenizerConfigSha256": template.tokenizerConfigSha256 ?? NSNull(),
                ] as [String: Any]
            }
            var overrideObject: [String: Any] = [:]
            for (key, override) in overrides {
                overrideObject[key] = [
                    "value": override.value.any,
                    "reason": override.reason,
                    "setAt": override.setAt,
                ] as [String: Any]
            }
            return [
                "schemaVersion": ModelCapabilities.schemaVersion,
                "modelID": modelID,
                "revision": revision ?? NSNull(),
                "source": source.rawValue,
                "probedBy": probed,
                "template": templateObject,
                "detected": detected.jsonObject,
                "overrides": overrideObject,
                "advisories": advisories,
            ]
        }

        /// sha256 over the canonical JSON of everything but `recordHash`.
        /// Server twin: `model_capabilities.record_hash`.
        public var recordHash: String {
            ModelCapabilities.sha256Hex(CanonicalJSON.encode(canonicalPayload))
        }

        /// The full JSON object, hash included.
        public var jsonObject: [String: Any] {
            var object = canonicalPayload
            object["recordHash"] = recordHash
            return object
        }

        /// Parse a record object, refusing a malformed one by name — the same
        /// checks the pinned schema states. Server twin:
        /// `model_capabilities.validate_record` + `read_record`.
        public static func parse(_ object: [String: Any]) throws -> Record {
            guard (object["schemaVersion"] as? Int) == ModelCapabilities.schemaVersion else {
                throw RecordError("schemaVersion must be \(ModelCapabilities.schemaVersion)")
            }
            guard let modelID = object["modelID"] as? String, !modelID.isEmpty else {
                throw RecordError("modelID must be a non-empty string")
            }
            guard let sourceText = object["source"] as? String,
                let source = Source(rawValue: sourceText)
            else { throw RecordError("source must be probe or heuristic") }
            guard let detectedObject = object["detected"] as? [String: Any] else {
                throw RecordError("detected must be an object")
            }
            let detected = try Detected.parse(detectedObject)
            var probedBy: ProbedBy?
            if let block = object["probedBy"] as? [String: Any] {
                probedBy = ProbedBy(
                    engine: block["engine"] as? String ?? "",
                    version: block["version"] as? String ?? "",
                    at: block["at"] as? String ?? "")
            }
            var template: TemplateHashes?
            if let block = object["template"] as? [String: Any] {
                template = TemplateHashes(
                    sha256: block["sha256"] as? String,
                    tokenizerConfigSha256: block["tokenizerConfigSha256"] as? String)
            }
            var overrides: [String: Override] = [:]
            for (key, raw) in object["overrides"] as? [String: Any] ?? [:] {
                guard let vocabulary = ModelCapabilities.overridableFields[key] else {
                    throw RecordError("overrides.\(key) is not an overridable field")
                }
                guard let entry = raw as? [String: Any],
                    let reason = entry["reason"] as? String, !reason.isEmpty
                else { throw RecordError("overrides.\(key) needs a value and a reason") }
                let value: OverrideValue
                if let allowed = vocabulary {
                    guard let text = entry["value"] as? String, allowed.contains(text) else {
                        throw RecordError(
                            "overrides.\(key).value must be one of "
                                + allowed.joined(separator: ", "))
                    }
                    value = .string(text)
                } else {
                    guard let number = entry["value"] as? NSNumber,
                        CFGetTypeID(number) == CFBooleanGetTypeID()
                    else { throw RecordError("overrides.\(key).value must be a boolean") }
                    value = .boolean(number.boolValue)
                }
                overrides[key] = Override(
                    value: value, reason: reason, setAt: entry["setAt"] as? String ?? "")
            }
            let record = Record(
                modelID: modelID, revision: object["revision"] as? String,
                source: source, probedBy: probedBy, template: template,
                detected: detected, overrides: overrides,
                advisories: object["advisories"] as? [String] ?? [])
            if let stored = object["recordHash"] as? String, stored != record.recordHash {
                throw RecordError("recordHash does not match the record's canonical bytes")
            }
            return record
        }

        /// The effective view.
        public func effective(path: String? = nil) -> ModelCapabilities {
            var detected = self.detected
            for (key, override) in overrides {
                switch (key, override.value) {
                case ("systemRole", .string(let text)):
                    detected.systemRole = SystemRole(rawValue: text) ?? detected.systemRole
                case ("thinkingSwitch", .string(let text)):
                    detected.thinkingSwitch =
                        ThinkingSwitch(rawValue: text) ?? detected.thinkingSwitch
                case ("thinkOpenInPrompt", .boolean(let flag)):
                    detected.thinkOpenInPrompt = flag
                default:
                    break
                }
            }
            return ModelCapabilities(
                modelID: modelID, revision: revision, source: source,
                systemRole: detected.systemRole, foldSeparator: detected.foldSeparator,
                thinkingSwitch: detected.thinkingSwitch,
                thinkOpenInPrompt: detected.thinkOpenInPrompt,
                effortVariableRead: detected.effortVariableRead,
                effortLevels: detected.effortLevels, thinkTokens: detected.thinkTokens,
                architecture: detected.architecture,
                templateSha256: template?.sha256,
                tokenizerConfigSha256: template?.tokenizerConfigSha256,
                overrides: overrides, advisories: advisories,
                recordHash: recordHash, path: path,
                reasoningChannel: detected.reasoningChannel,
                clockVariable: detected.clockVariable)
        }
    }

    // MARK: - The effective view

    public let modelID: String
    public let revision: String?
    public let source: Source
    public let systemRole: SystemRole
    public let foldSeparator: String?
    public let thinkingSwitch: ThinkingSwitch
    public let thinkOpenInPrompt: Bool?
    public let effortVariableRead: Bool?
    public let effortLevels: [String: EffortVerdict]?
    public let thinkTokens: ThinkTokens
    public let architecture: Architecture?
    public let templateSha256: String?
    public let tokenizerConfigSha256: String?
    public let overrides: [String: Override]
    public let advisories: [String]
    public let recordHash: String?
    /// Workspace-relative record path when the view came from a file.
    public let path: String?
    /// How the template separates reasoning from the answer when it does not
    /// use `<think>` tags (the record's `reasoningChannel`), or nil.
    public let reasoningChannel: ReasoningChannel?
    /// The clock variable the template reads (the record's `clockVariable`).
    public let clockVariable: ClockVariable?

    public init(
        modelID: String, revision: String?, source: Source, systemRole: SystemRole,
        foldSeparator: String?, thinkingSwitch: ThinkingSwitch, thinkOpenInPrompt: Bool?,
        effortVariableRead: Bool?, effortLevels: [String: EffortVerdict]?,
        thinkTokens: ThinkTokens, architecture: Architecture?, templateSha256: String?,
        tokenizerConfigSha256: String?, overrides: [String: Override] = [:],
        advisories: [String] = [], recordHash: String? = nil, path: String? = nil,
        reasoningChannel: ReasoningChannel? = nil, clockVariable: ClockVariable? = nil
    ) {
        self.reasoningChannel = reasoningChannel
        self.clockVariable = clockVariable
        self.modelID = modelID
        self.revision = revision
        self.source = source
        self.systemRole = systemRole
        self.foldSeparator = foldSeparator
        self.thinkingSwitch = thinkingSwitch
        self.thinkOpenInPrompt = thinkOpenInPrompt
        self.effortVariableRead = effortVariableRead
        self.effortLevels = effortLevels
        self.thinkTokens = thinkTokens
        self.architecture = architecture
        self.templateSha256 = templateSha256
        self.tokenizerConfigSha256 = tokenizerConfigSha256
        self.overrides = overrides
        self.advisories = advisories
        self.recordHash = recordHash
        self.path = path
    }

    public var isProbed: Bool { source == .probe }
    public var hasSystemRole: Bool { systemRole == .systemTurn }
    public var systemPromptDeliverable: Bool { systemRole != .unsupported }
    public var hasThinkingSwitch: Bool { thinkingSwitch == .supported }

    public var acceptedEfforts: [String] {
        ModelCapabilities.effortCandidates.filter { effortLevels?[$0] == .accepted }
    }

    /// The template takes a reasoning-effort LEVEL and has no thinking
    /// switch: it reads `reasoning_effort` while `enable_thinking` changes
    /// nothing it renders, so there is no render that says "off". A level
    /// counts when the probe saw the template accept it, or when the id
    /// heuristic assumes it. A record whose `thinkingSwitch` a person
    /// overrode is never read this way: the override keeps the meaning it
    /// had before this fact existed. Server twin: `Capabilities.effort_only`.
    public var isEffortOnly: Bool {
        thinkingSwitch != .supported && overrides["thinkingSwitch"] == nil
            && effortVariableRead == true && !usableEfforts.isEmpty
    }

    /// The levels a declaration may name: accepted by the probed template,
    /// or assumed by the id heuristic. Server twin:
    /// `Capabilities.usable_efforts`.
    public var usableEfforts: [String] {
        ModelCapabilities.effortCandidates.filter {
            effortLevels?[$0] == .accepted || effortLevels?[$0] == .assumed
        }
    }

    /// Whether a non-off effort reaches this template at all: through a
    /// thinking switch, or as a level on a template that has none. Server
    /// twin: `Capabilities.has_reasoning_mode`.
    public var hasReasoningMode: Bool { hasThinkingSwitch || isEffortOnly }

    /// The least effort the template accepts, in the candidates' fixed
    /// order: what an `off` render becomes on an effort-only template.
    public var lowestAcceptedEffort: String? { usableEfforts.first }

    /// The template variables that keep a render from reading the clock: the
    /// clock variable set empty, when the probe saw that an empty value
    /// writes no date. Server twin: `Capabilities.clock_pin`.
    public var clockPin: [String: String] {
        guard let clockVariable, clockVariable.emptyOmits else { return [:] }
        return [clockVariable.name: ""]
    }

    /// The verdict on one level, or nil when this record never judged it.
    public func effortVerdict(_ effort: String) -> EffortVerdict? {
        effortLevels?[effort]
    }

    public func withAdvisory(_ note: String) -> ModelCapabilities {
        ModelCapabilities(
            modelID: modelID, revision: revision, source: source, systemRole: systemRole,
            foldSeparator: foldSeparator, thinkingSwitch: thinkingSwitch,
            thinkOpenInPrompt: thinkOpenInPrompt, effortVariableRead: effortVariableRead,
            effortLevels: effortLevels, thinkTokens: thinkTokens, architecture: architecture,
            templateSha256: templateSha256, tokenizerConfigSha256: tokenizerConfigSha256,
            overrides: overrides, advisories: advisories + [note], recordHash: recordHash,
            path: path, reasoningChannel: reasoningChannel, clockVariable: clockVariable)
    }

    /// The compact provenance a run's `config.json` carries under
    /// `notes.modelCapabilities`. Server twin: `Capabilities.stamp`.
    public var stamp: [String: Any] {
        var levels: Any = NSNull()
        if let effortLevels { levels = effortLevels.mapValues { $0.rawValue } }
        return [
            "source": source.rawValue,
            "record": path ?? NSNull(),
            "recordHash": recordHash ?? NSNull(),
            "templateSha256": templateSha256 ?? NSNull(),
            "systemRole": systemRole.rawValue,
            "thinkingSwitch": thinkingSwitch.rawValue,
            "thinkOpenInPrompt": thinkOpenInPrompt ?? NSNull(),
            "effortVariableRead": effortVariableRead ?? NSNull(),
            "effortLevels": levels,
            "overrides": overrides.mapValues { $0.value.any },
        ]
    }

    /// The preregistration's account: one line per fact, in the words both
    /// engines print. Server twin: `Capabilities.summary_lines`.
    public var summaryLines: [String] {
        let levels = effortLevels ?? [:]
        let effortText = ModelCapabilities.effortCandidates
            .compactMap { level in levels[level].map { "\(level) \($0.rawValue)" } }
            .joined(separator: ", ")
        let overrideText = overrides.keys.sorted().map { key in
            let override = overrides[key]!
            return "\(key)=\(override.value.description) (\(override.reason))"
        }.joined(separator: ", ")
        var first = "- **Model capabilities:** source \(source.rawValue)"
        if let path { first += ", record `\(path)`" }
        if let recordHash { first += " (hash `\(recordHash)`)" }
        var role = "- **System role:** \(systemRole.rawValue)"
        if systemRole == .foldedIntoUser {
            role += " (separator \(CanonicalJSON.pythonRepr(foldSeparator ?? "")))"
        }
        var thinking = "- **Thinking switch:** \(thinkingSwitch.rawValue)"
        if thinkingSwitch == .supported, let open = thinkOpenInPrompt {
            thinking += ", opening tag in prompt \(open ? "true" : "false")"
        }
        return [
            first, role, thinking,
            "- **Reasoning effort levels:** " + (effortText.isEmpty ? "none" : effortText),
            "- **Capability overrides:** " + (overrideText.isEmpty ? "none" : overrideText),
        ] + optionalSummaryLines
    }

    /// The lines only a template with these facts gets, so every summary
    /// printed before they existed is unchanged. Server twin:
    /// `Capabilities._optional_summary_lines`.
    private var optionalSummaryLines: [String] {
        var lines: [String] = []
        if isEffortOnly {
            lines.append(
                "- **Reasoning without a switch:** the template takes an effort level "
                    + "and has no off; an off render uses \(lowestAcceptedEffort ?? "")")
        }
        if let reasoningChannel {
            lines.append(
                "- **Reasoning channel:** separate messages "
                    + "(`\(reasoningChannel.reasoningHeader)` then "
                    + "`\(reasoningChannel.answerHeader)`), recorded as a `<think>` "
                    + "block before the answer")
        }
        if let clockVariable {
            lines.append(
                "- **Template clock:** reads `\(clockVariable.name)`; "
                    + (clockVariable.emptyOmits
                        ? "rendered empty, so the prompt carries no date"
                        : "an empty value does not remove the date, so the prompt "
                            + "changes with the day"))
        }
        return lines
    }

    // MARK: - The heuristic fallback

    public static func heuristicAdvisory(modelID: String) -> String {
        "model capabilities for \(modelID) derive from the model id, not from its "
            + "chat template — no probed record under \(directory)/; the declaration "
            + "was gated on the old family rule (qwen → thinking switch + effort "
            + "levels assumed, gemma → system text folded into the first user "
            + "turn). Probe the pinned template: steerlab-server model capabilities "
            + "<modelID> --probe, or on the Mac steerlab-cli model capabilities "
            + "<modelID> --probe"
    }

    /// Model-id fragments (lower case) of the families the id heuristic
    /// takes to have an effort level and no thinking switch. Server twin:
    /// `model_capabilities.EFFORT_ONLY_FAMILIES`.
    public static let effortOnlyFamilies = ["muse-glimmer"]

    /// Today's id heuristics, as a record that SAYS it is one — the
    /// pre-record rules exactly, so a consumer with no tokenizer behaves as
    /// it always did. Server twin: `model_capabilities.heuristic`.
    public static func heuristic(modelID: String, revision: String? = nil) -> Record {
        let lowered = modelID.lowercased()
        let isQwen = lowered.contains("qwen")
        let isGemma = lowered.contains("gemma")
        // A family whose template takes an effort level and has no switch.
        // A frozen study is checked against this heuristic, so it has to
        // know the family; every other id gets the record it always got.
        let isEffortOnly = effortOnlyFamilies.contains { lowered.contains($0) }
        let assumedLevels: [String: EffortVerdict]? =
            isQwen
            ? ["low": .assumed, "medium": .assumed, "xhigh": .assumed]
            : isEffortOnly
                ? Dictionary(uniqueKeysWithValues: effortCandidates.map { ($0, .assumed) })
                : nil
        return Record(
            modelID: modelID, revision: revision, source: .heuristic,
            probedBy: nil, template: nil,
            detected: Detected(
                systemRole: isGemma ? .foldedIntoUser : .systemTurn,
                systemRoleDetail: "assumed from the model id",
                foldSeparator: isGemma ? "\n\n" : nil,
                thinkingSwitch: isQwen ? .supported : .unsupported,
                thinkOpenInPrompt: nil, effortVariableRead: isEffortOnly ? true : nil,
                effortLevels: assumedLevels,
                thinkTokens: .init(open: nil, close: nil), architecture: nil),
            overrides: [:], advisories: [heuristicAdvisory(modelID: modelID)])
    }

    public static func heuristicView(modelID: String, revision: String? = nil) -> ModelCapabilities {
        heuristic(modelID: modelID, revision: revision).effective()
    }

    // MARK: - Hashing

    public static func sha256Hex(_ text: String) -> String {
        SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    public static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// The hash of the template SOURCE the engine rendered with. Server twin:
    /// `model_capabilities.template_sha256`.
    public static func templateSha256(_ source: String) -> String { sha256Hex(source) }

    // MARK: - The per-process registry

    /// Capabilities registered for a loaded model, keyed by model id — what
    /// `PromptRendering` reads when a caller passes none, so a render can
    /// never disagree with the record the load ensured. Registered by
    /// `ExperimentTasks.loadContainer` / the Playground load; absent means
    /// the heuristic (which says so).
    private static let registry = Mutex<[String: ModelCapabilities]>([:])

    public static func register(_ capabilities: ModelCapabilities, for modelID: String) {
        registry.withLock { $0[modelID] = capabilities }
    }

    public static func registered(for modelID: String) -> ModelCapabilities? {
        registry.withLock { $0[modelID] }
    }

    public static func forgetRegistered() {
        registry.withLock { $0.removeAll() }
    }
}

// MARK: - Canonical JSON

/// The canonical text both engines hash: keys sorted by UTF-8 bytes (which is
/// code-point order for the record's ASCII keys — NOT Foundation's
/// `.sortedKeys`, whose comparison is not byte order), compact separators,
/// raw UTF-8, Python's minimal escaping. Server twin:
/// `model_capabilities.canonical_json` (`json.dumps(sort_keys=True,
/// separators=(",", ":"), ensure_ascii=False)`).
public enum CanonicalJSON {

    public static func encode(_ value: Any) -> String {
        var out = ""
        append(value, to: &out)
        return out
    }

    private static func append(_ value: Any, to out: inout String) {
        switch value {
        case is NSNull:
            out += "null"
        case let number as NSNumber:
            if CFGetTypeID(number) == CFBooleanGetTypeID() {
                out += number.boolValue ? "true" : "false"
            } else if let int = value as? Int {
                out += String(int)
            } else {
                out += "\(number.doubleValue)"
            }
        case let text as String:
            appendString(text, to: &out)
        case let array as [Any]:
            out += "["
            for (index, element) in array.enumerated() {
                if index > 0 { out += "," }
                append(element, to: &out)
            }
            out += "]"
        case let object as [String: Any]:
            out += "{"
            let keys = object.keys.sorted { $0.utf8.lexicographicallyPrecedes($1.utf8) }
            for (index, key) in keys.enumerated() {
                if index > 0 { out += "," }
                appendString(key, to: &out)
                out += ":"
                append(object[key]!, to: &out)
            }
            out += "}"
        default:
            out += "null"
        }
    }

    private static func appendString(_ text: String, to out: inout String) {
        out += "\""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{08}": out += "\\b"
            case "\u{0C}": out += "\\f"
            default:
                if scalar.value < 0x20 {
                    out += String(format: "\\u%04x", scalar.value)
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        out += "\""
    }

    /// Python's `repr` of a short string, for the one place a separator is
    /// displayed (`'\n\n'`): single quotes, the same escapes.
    public static func pythonRepr(_ text: String) -> String {
        var out = "'"
        for scalar in text.unicodeScalars {
            switch scalar {
            case "'": out += "\\'"
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            default:
                if scalar.value < 0x20 || scalar.value == 0x7f {
                    out += String(format: "\\x%02x", scalar.value)
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        return out + "'"
    }
}

// MARK: - The probe

/// Derive a record from a renderer. Server twin: `model_capabilities.probe`.
///
/// Each verdict is a render comparison, never a regex over the template
/// source: `systemRole` from `[user]` vs `[system, user]` (folded when the
/// second is the first with the system text prepended inside the user turn,
/// separator recorded; unsupported when the template raises on, or drops,
/// the turn); `thinkingSwitch` from `enable_thinking` true vs false;
/// `effortLevels` from thinking-on renders per candidate, after a bogus
/// value settles whether `reasoning_effort` is read at all (so a template
/// whose default equals a candidate is still `accepted`, not `ignored`).
public enum ModelCapabilitiesProbe {

    /// Render a chat WITH a generation prompt under extra template variables,
    /// throwing on a template refusal.
    public typealias Render = (_ messages: [[String: String]], _ context: [String: Any]) throws -> String

    public static func probe(
        render: Render, modelID: String, revision: String?,
        thinkTokenID: ((String) -> Int?)? = nil,
        architecture: ModelCapabilities.Architecture? = nil,
        templateSha256: String? = nil, tokenizerConfigSha256: String? = nil,
        engine: String = RepEReader.substrate, engineVersion: String,
        probedAt: String = ModelCapabilitiesProbe.now()
    ) throws -> ModelCapabilities.Record {
        let user = [["role": "user", "content": ModelCapabilities.probeUserText]]
        let withSystem = [["role": "system", "content": ModelCapabilities.probeSystemText]] + user

        func attempt(_ messages: [[String: String]], _ context: [String: Any] = [:]) -> Result<String, Error> {
            Result { try render(messages, context) }
        }

        // -- systemRole
        guard case .success(let plain) = attempt(user) else {
            throw ModelCapabilities.RecordError(
                "the chat template of \(modelID) refuses a plain user turn")
        }
        var systemRole: ModelCapabilities.SystemRole
        var detail: String?
        var foldSeparator: String?
        switch attempt(withSystem) {
        case .failure:
            // Engine-neutral on purpose: the two Jinja engines spell the
            // exception differently, and the detail is pinned cross-engine.
            systemRole = .unsupported
            detail = "the template raises on a system turn"
        case .success(let framed):
            guard let systemRange = framed.range(of: ModelCapabilities.probeSystemText) else {
                systemRole = .unsupported
                detail = "the template silently drops a system turn"
                break
            }
            let prefix = plain.range(of: ModelCapabilities.probeUserText)
                .map { String(plain[..<$0.lowerBound]) } ?? ""
            let userRange = framed.range(of: ModelCapabilities.probeUserText)
            let folded = !prefix.isEmpty && framed.hasPrefix(prefix)
                && userRange.map { systemRange.lowerBound < $0.lowerBound } == true
            if folded, let userRange {
                let separator = String(framed[systemRange.upperBound ..< userRange.lowerBound])
                let hand = attempt([[
                    "role": "user",
                    "content": ModelCapabilities.probeSystemText + separator
                        + ModelCapabilities.probeUserText,
                ]])
                if case .success(let handRendered) = hand, handRendered == framed {
                    systemRole = .foldedIntoUser
                    foldSeparator = separator
                } else {
                    systemRole = .systemTurn
                    detail = "system text appears inside the user turn but not as a "
                        + "plain prefix; treated as a system turn"
                }
            } else {
                systemRole = .systemTurn
            }
        }

        // -- thinkingSwitch
        let on = attempt(user, ["enable_thinking": true])
        let off = attempt(user, ["enable_thinking": false])
        var thinkingSwitch = ModelCapabilities.ThinkingSwitch.unsupported
        var thinkOpenInPrompt: Bool?
        var onText: String?
        if case .success(let onRendered) = on, case .success(let offRendered) = off,
            onRendered != offRendered
        {
            thinkingSwitch = .supported
            onText = onRendered
            thinkOpenInPrompt = Self.trailingTrimmed(onRendered)
                .hasSuffix(ModelCapabilities.thinkOpenToken)
        }

        // -- effortLevels
        var effortVariableRead: Bool?
        var levels: [String: ModelCapabilities.EffortVerdict]?
        if thinkingSwitch == .supported, let onText {
            let bogus = attempt(user, [
                "enable_thinking": true, "reasoning_effort": ModelCapabilities.effortProbeValue,
            ])
            let read: Bool
            switch bogus {
            case .failure: read = true
            case .success(let rendered): read = rendered != onText
            }
            var verdicts: [String: ModelCapabilities.EffortVerdict] = [:]
            for candidate in ModelCapabilities.effortCandidates {
                guard read else {
                    verdicts[candidate] = .ignored
                    continue
                }
                switch attempt(user, ["enable_thinking": true, "reasoning_effort": candidate]) {
                case .failure: verdicts[candidate] = .rejected
                case .success: verdicts[candidate] = .accepted
                }
            }
            effortVariableRead = read
            levels = verdicts
        } else {
            // No switch. Ask whether the template reads the effort on its
            // own: the same bogus-value test, with no enable_thinking beside
            // it. Only a template that READS it gets levels; every other
            // switch-less template keeps the nils it has always recorded.
            let read: Bool
            switch attempt(user, ["reasoning_effort": ModelCapabilities.effortProbeValue]) {
            case .failure: read = true
            case .success(let rendered): read = rendered != plain
            }
            if read {
                var verdicts: [String: ModelCapabilities.EffortVerdict] = [:]
                for candidate in ModelCapabilities.effortCandidates {
                    switch attempt(user, ["reasoning_effort": candidate]) {
                    case .failure: verdicts[candidate] = .rejected
                    case .success: verdicts[candidate] = .accepted
                    }
                }
                effortVariableRead = true
                levels = verdicts
            }
        }

        // -- reasoningChannel, clockVariable (optional keys): recorded only
        // when found, so a template with neither keeps its record bytes.
        var channel: ModelCapabilities.ReasoningChannel?
        if case .success(let spoken) = attempt(user + [[
            "role": "assistant", "content": ModelCapabilities.probeAnswerText,
            "reasoning_content": ModelCapabilities.probeReasoningText,
        ]]) {
            channel = reasoningChannel(in: spoken, tokenID: thinkTokenID)
        }
        var clock: ModelCapabilities.ClockVariable?
        if case .success(let dated) = attempt(
            user, [ModelCapabilities.clockVariableName: ModelCapabilities.clockProbeValue]),
            firstIndex(
                of: Array(ModelCapabilities.clockProbeValue.unicodeScalars),
                in: Array(dated.unicodeScalars)) != nil
        {
            var omits = false
            if case .success(let undated) = attempt(
                user, [ModelCapabilities.clockVariableName: ""])
            {
                omits = isDeletion(
                    full: dated, part: undated, needle: ModelCapabilities.clockProbeValue)
            }
            clock = .init(name: ModelCapabilities.clockVariableName, emptyOmits: omits)
        }

        let detected = ModelCapabilities.Detected(
            systemRole: systemRole, systemRoleDetail: detail, foldSeparator: foldSeparator,
            thinkingSwitch: thinkingSwitch, thinkOpenInPrompt: thinkOpenInPrompt,
            effortVariableRead: effortVariableRead, effortLevels: levels,
            thinkTokens: .init(
                open: thinkTokenID?(ModelCapabilities.thinkOpenToken),
                close: thinkTokenID?(ModelCapabilities.thinkCloseToken)),
            architecture: architecture, reasoningChannel: channel, clockVariable: clock)
        return ModelCapabilities.Record(
            modelID: modelID, revision: revision, source: .probe,
            probedBy: .init(engine: engine, version: engineVersion, at: probedAt),
            template: .init(sha256: templateSha256, tokenizerConfigSha256: tokenizerConfigSha256),
            detected: detected)
    }

    // MARK: The probe's text rules (code points, as the server counts them)

    /// Every special-token-shaped span of `text` as `[start, end)` offsets in
    /// Unicode scalars: a `<`, then one or more scalars that are neither
    /// `<`, `>` nor whitespace, then `>`. Scanned left to right, never
    /// overlapping. Server twin: `model_capabilities.marker_spans`.
    public static func markerSpans(_ text: String) -> [(start: Int, end: Int)] {
        markerSpans(Array(text.unicodeScalars))
    }

    static func markerSpans(_ scalars: [Unicode.Scalar]) -> [(start: Int, end: Int)] {
        var spans: [(start: Int, end: Int)] = []
        func nextOpen(from index: Int) -> Int? {
            var cursor = index
            while cursor < scalars.count {
                if scalars[cursor] == "<" { return cursor }
                cursor += 1
            }
            return nil
        }
        var index = nextOpen(from: 0)
        while let open = index {
            var end = open + 1
            while end < scalars.count, scalars[end] != "<", scalars[end] != ">",
                !scalars[end].properties.isWhitespace
            {
                end += 1
            }
            if end < scalars.count, scalars[end] == ">", end > open + 1 {
                spans.append((open, end + 1))
                index = nextOpen(from: end + 1)
            } else {
                index = nextOpen(from: open + 1)
            }
        }
        return spans
    }

    private static func text(_ scalars: ArraySlice<Unicode.Scalar>) -> String {
        var view = String.UnicodeScalarView()
        view.append(contentsOf: scalars)
        return String(view)
    }

    /// The first offset at which `needle` occurs in `haystack`, by scalars.
    private static func firstIndex(
        of needle: [Unicode.Scalar], in haystack: [Unicode.Scalar]
    ) -> Int? {
        guard !needle.isEmpty, haystack.count >= needle.count else { return nil }
        for start in 0 ... (haystack.count - needle.count)
        where haystack[start] == needle[0]
            && Array(haystack[start ..< start + needle.count]) == needle
        {
            return start
        }
        return nil
    }

    private static func lastIndex(
        of needle: [Unicode.Scalar], in haystack: ArraySlice<Unicode.Scalar>
    ) -> Int? {
        guard !needle.isEmpty, haystack.count >= needle.count else { return nil }
        var start = haystack.endIndex - needle.count
        while start >= haystack.startIndex {
            if Array(haystack[start ..< start + needle.count]) == needle { return start }
            start -= 1
        }
        return nil
    }

    private static func asciiLowered(_ scalars: [Unicode.Scalar]) -> [Unicode.Scalar] {
        scalars.map { scalar in
            scalar.value >= 0x41 && scalar.value <= 0x5A
                ? Unicode.Scalar(scalar.value + 32)! : scalar
        }
    }

    /// The message-channel convention a rendered assistant turn shows, or
    /// nil. `text` is the render of `[user, assistant]` where the assistant
    /// turn carries the probe's reasoning as `reasoning_content` and the
    /// probe's answer as `content`. Recognised when the reasoning is written
    /// before the answer, no `<think>` tag stands between or before them,
    /// and the text between the two is exactly `END START header MESSAGE`
    /// (three marker spans around a plain header) while the reasoning itself
    /// is preceded by `START other-header MESSAGE`; the two headers must end
    /// differently. Server twin: `model_capabilities.reasoning_channel_of`.
    public static func reasoningChannel(
        in rendered: String, tokenID: ((String) -> Int?)? = nil
    ) -> ModelCapabilities.ReasoningChannel? {
        let scalars = Array(rendered.unicodeScalars)
        let reasoning = Array(ModelCapabilities.probeReasoningText.unicodeScalars)
        let answer = Array(ModelCapabilities.probeAnswerText.unicodeScalars)
        guard let reasoningAt = firstIndex(of: reasoning, in: scalars),
            let answerAt = firstIndex(of: answer, in: scalars),
            answerAt >= reasoningAt + reasoning.count
        else { return nil }
        let before = Array(scalars[..<reasoningAt])
        let handoff = Array(scalars[(reasoningAt + reasoning.count) ..< answerAt])
        let folded = asciiLowered(before + handoff)
        if firstIndex(of: Array("<think".unicodeScalars), in: folded) != nil
            || firstIndex(of: Array("</think".unicodeScalars), in: folded) != nil
        {
            return nil
        }
        let spans = markerSpans(handoff)
        guard spans.count == 3, spans[0].start == 0, spans[1].start == spans[0].end,
            spans[2].end == handoff.count
        else { return nil }
        let endOfMessage = Array(handoff[spans[0].start ..< spans[0].end])
        let start = Array(handoff[spans[1].start ..< spans[1].end])
        let answerHeader = Array(handoff[spans[1].end ..< spans[2].start])
        let message = Array(handoff[spans[2].start ..< spans[2].end])
        guard !answerHeader.isEmpty, !answerHeader.contains("<"), !answerHeader.contains(">")
        else { return nil }
        guard before.count >= message.count,
            Array(before[(before.count - message.count)...]) == message
        else { return nil }
        let opened = before[..<(before.count - message.count)]
        guard let startAt = lastIndex(of: start, in: opened) else { return nil }
        let reasoningHeader = Array(opened[(startAt + start.count)...])
        guard !reasoningHeader.isEmpty, !reasoningHeader.contains("<"),
            !reasoningHeader.contains(">")
        else { return nil }
        let reasoningHeaderText = text(reasoningHeader[...])
        let answerHeaderText = text(answerHeader[...])
        guard channelMarks(reasoningHeader: reasoningHeaderText, answerHeader: answerHeaderText)
            != nil
        else { return nil }
        let startText = text(start[...])
        let messageText = text(message[...])
        let endText = text(endOfMessage[...])
        return ModelCapabilities.ReasoningChannel(
            start: startText, message: messageText, endOfMessage: endText,
            reasoningHeader: reasoningHeaderText, answerHeader: answerHeaderText,
            startTokenID: tokenID?(startText), messageTokenID: tokenID?(messageText),
            endOfMessageTokenID: tokenID?(endText))
    }

    /// What is left of each header after their common prefix (`assistant
    /// to=self` / `assistant to=user` → `self` / `user`), or nil when either
    /// remainder is empty. A generated header is a REASONING header exactly
    /// when it ends with the first mark. Server twin:
    /// `model_capabilities.channel_marks`.
    public static func channelMarks(
        reasoningHeader: String, answerHeader: String
    ) -> (reasoning: String, answer: String)? {
        let first = Array(reasoningHeader.unicodeScalars)
        let second = Array(answerHeader.unicodeScalars)
        var shared = 0
        while shared < min(first.count, second.count), first[shared] == second[shared] {
            shared += 1
        }
        guard shared < first.count, shared < second.count else { return nil }
        return (text(first[shared...]), text(second[shared...]))
    }

    /// Whether `part` is `full` with ONE contiguous span removed, and that
    /// span holds `needle`, counted in Unicode scalars. The test for "an
    /// empty value removes the date, and nothing else moves". Server twin:
    /// `model_capabilities.is_deletion_of`.
    public static func isDeletion(full: String, part: String, needle: String) -> Bool {
        let whole = Array(full.unicodeScalars)
        let rest = Array(part.unicodeScalars)
        guard rest.count < whole.count else { return false }
        var prefix = 0
        while prefix < rest.count, whole[prefix] == rest[prefix] { prefix += 1 }
        var suffix = 0
        while suffix < rest.count - prefix,
            whole[whole.count - 1 - suffix] == rest[rest.count - 1 - suffix]
        {
            suffix += 1
        }
        guard prefix + suffix == rest.count else { return false }
        let removed = Array(whole[prefix ..< (whole.count - suffix)])
        return firstIndex(of: Array(needle.unicodeScalars), in: removed) != nil
    }

    static func trailingTrimmed(_ text: String) -> String {
        var scalars = Substring(text)
        while let last = scalars.last, last.isWhitespace { scalars = scalars.dropLast() }
        return String(scalars)
    }

    static func message(of error: Error) -> String {
        String(describing: error)
    }

    public static func now() -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime]
        formatter.timeZone = TimeZone(identifier: "UTC")
        return formatter.string(from: Date())
    }
}
