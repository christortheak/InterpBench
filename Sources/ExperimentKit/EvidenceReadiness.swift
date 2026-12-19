import Foundation

/// Whether a run's verified evidence archive is ready, as the engine's
/// record of the run says it (`evidenceReadiness`, beside `evidenceBundle`).
///
/// The engine's rule is one sentence: `evidenceBundle` is on a job's record
/// if, and only if, a verified archive of the run is ready. A repair that
/// could not make a corrected archive, or a run its own parts contradict,
/// leaves no `evidenceBundle`, and says why here, with the files concerned
/// and the repair. The archive the record named before is kept on the
/// server, apart (`withheld`), for a deliberate look; it is never imported
/// as the run's evidence.
///
/// A record with no `evidenceReadiness` was never examined, and reads as it
/// always did. A state this app does not know is not ready: nothing is
/// imported on a word it cannot read.
public struct EvidenceReadiness: Codable, Sendable, Equatable {
    public struct Repair: Codable, Sendable, Equatable {
        /// `wait`, `packageOnServer`, or `inspectFiles`.
        public var action: String?
        public var message: String?
        public var command: String?

        public init(action: String? = nil, message: String? = nil, command: String? = nil) {
            self.action = action
            self.message = message
            self.command = command
        }
    }

    /// `ready`, `retrying`, `incomplete`, or `unconfirmed`.
    public var state: String
    public var reason: String?
    public var repair: Repair?
    /// Relative to the run directory.
    public var affectedFiles: [String]?

    public init(
        state: String, reason: String? = nil, repair: Repair? = nil,
        affectedFiles: [String]? = nil
    ) {
        self.state = state
        self.reason = reason
        self.repair = repair
        self.affectedFiles = affectedFiles
    }

    public var isReady: Bool { state == "ready" }

    /// What to tell the researcher in place of an import: that the evidence
    /// is not ready, why, and the repair. Never a suggestion to submit the
    /// study again.
    public func notReadySentence(run: String) -> String {
        let lead: String
        switch state {
        case "retrying":
            lead = "The evidence of \(run) is not ready yet"
        case "unconfirmed":
            lead = "The evidence of \(run) is not confirmed"
        default:
            lead = "The evidence of \(run) is not ready"
        }
        var sentence = lead
        if let reason, !reason.isEmpty { sentence += ": \(reason)" }
        if !sentence.hasSuffix(".") { sentence += "." }
        if let message = repair?.message, !message.isEmpty {
            sentence += " \(message)"
        }
        return sentence
    }

    /// The readiness in a job's result payload, wherever the run's result
    /// sits in it (`result`, `result.runResult`, or `result.result`,
    /// outermost first, as the engine reads it); nil when the record
    /// carries none.
    public static func of(jobResult result: [String: JSONValue]?) -> EvidenceReadiness? {
        guard let result else { return nil }
        for path in [[], ["runResult"], ["result"]] as [[String]] {
            var place: [String: JSONValue] = result
            var found = true
            for key in path {
                guard case .object(let inner)? = place[key] else {
                    found = false
                    break
                }
                place = inner
            }
            guard found, case .object(let said)? = place["evidenceReadiness"] else { continue }
            return EvidenceReadiness(said)
        }
        return nil
    }

    init(_ said: [String: JSONValue]) {
        func string(_ value: JSONValue?) -> String? {
            if case .string(let string)? = value { return string }
            return nil
        }
        // A readiness with no state it can be read by is not ready.
        state = string(said["state"]) ?? "unreadable"
        reason = string(said["reason"])
        if case .object(let repair)? = said["repair"] {
            self.repair = Repair(
                action: string(repair["action"]), message: string(repair["message"]),
                command: string(repair["command"]))
        }
        if case .array(let files)? = said["affectedFiles"] {
            affectedFiles = files.compactMap { string($0) }
        }
    }
}
