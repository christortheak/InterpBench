import CryptoKit
import Foundation

/// A conversation the `playground` verbs keep in a workspace's `playground/`
/// folder (public issue #23).
///
/// A playground transcript is EXPLORATORY. It is the command-line form of
/// looking: load a model, steer it, read what it writes, change one thing, and
/// look again. It is never a study's evidence, no analysis verb reads one, and
/// the file says so in its own first lines.
///
/// What the file is for is being able to do again what looked interesting, so
/// every generated turn records the model, the engine, the steering, and the
/// sampling settings it was written under, and a digest of the turns the model
/// saw. Every turn also carries a digest of its own role, marks, recorded
/// settings, and text. A
/// turn changed in the file by hand no longer matches, and the verbs refuse
/// the transcript and name `playground edit`: text a person wrote must not
/// pass for text the model generated. The digest guards against a mistake. It
/// is not a seal, since someone who edits the file can also compute it again.
///
/// The engine renders every turn without the whitespace at its ends, and
/// leaves out a turn that is empty without it (`prompt_render.render_messages`).
/// So the file holds a turn a person wrote in that form, never holds an empty
/// turn, and counts a turn the model wrote, in a context, as the engine
/// renders it (`rendered`). A turn the model wrote is otherwise kept as the
/// model wrote it.
public struct PlaygroundTranscript: Codable, Sendable, Equatable {

    public static let kind = "steerlab.playgroundTranscript"
    public static let currentSchemaVersion = 1
    /// The workspace folder transcripts live in. Never `runs/`.
    public static let folderName = "playground"
    public static let notice =
        "A playground transcript is exploratory. It is not a study's evidence, and no "
        + "analysis command reads it. To carry a setting into a study, create an agent "
        + "with the vector, layer, and strength recorded here, and use the study lifecycle."

    public var kind: String
    public var schemaVersion: Int
    public var exploratory: Bool
    public var notice: String
    /// The transcript this one was branched from, when it was.
    public var branchedFrom: BranchOrigin?
    public var turns: [Turn]

    public init(branchedFrom: BranchOrigin? = nil, turns: [Turn] = []) {
        self.kind = Self.kind
        self.schemaVersion = Self.currentSchemaVersion
        self.exploratory = true
        self.notice = Self.notice
        self.branchedFrom = branchedFrom
        self.turns = turns
    }

    // MARK: - Parts

    public struct BranchOrigin: Codable, Sendable, Equatable {
        /// The source transcript, as a path inside the workspace.
        public var transcript: String
        /// The last turn copied, counted from 1.
        public var turn: Int
        /// SHA-256 of the source file's bytes when the branch was made.
        public var fileSHA256: String
    }

    public enum Role: String, Codable, Sendable, Equatable {
        case user, assistant
    }

    /// Who first wrote a turn.
    public enum Origin: String, Codable, Sendable, Equatable {
        /// A user turn. A researcher (or an agent acting for one) wrote it.
        case typed
        /// An assistant turn the model generated.
        case generated
        /// An assistant turn a researcher wrote, added without generating.
        case seeded
    }

    public struct FirstVersion: Codable, Sendable, Equatable {
        public var text: String
    }

    /// One continuation of an assistant turn from the middle of the turn.
    public struct Continuation: Codable, Sendable, Equatable {
        /// SHA-256 of the turn's text before the model continued it, as the
        /// engine rendered it.
        public var prefixSHA256: String
        /// How long that prefix was, so a reader can see where the
        /// continuation begins. The count is of Unicode code points (what
        /// Python's `len` counts), which every reader counts alike: a count
        /// of what a person sees as one character differs from one language
        /// to the next for an emoji or an accent written as its own code
        /// point. It is the turn's present text only while the turn has not
        /// been edited since.
        public var prefixCharacters: Int
        public var generation: Generation
    }

    public struct Turn: Codable, Sendable, Equatable {
        public var role: Role
        public var origin: Origin
        public var text: String
        /// True for a turn whose text was changed after it was first written.
        /// Absent when it was not.
        public var edited: Bool?
        /// The text of a turn that holds something the model wrote (a
        /// generated turn, or a seeded one the model continued) before its
        /// first edit. Kept once: a second edit does not replace it.
        public var firstVersion: FirstVersion?
        /// How a generated turn was produced. Absent for a turn nobody
        /// generated.
        public var generation: Generation?
        public var continuations: [Continuation]?
        public var digest: String

        public var isEdited: Bool { edited == true }

        /// The digest this turn's role, marks, recorded settings, and text
        /// give now.
        public var computedDigest: String {
            var lines = [
                "steerlab.playground.turn.v1", role.rawValue, origin.rawValue,
                isEdited ? "edited" : "unedited",
                firstVersion.map { PlaygroundTranscript.sha256Hex($0.text) } ?? "-",
                generation.map(PlaygroundTranscript.recordDigest) ?? "-",
                String(continuations?.count ?? 0),
            ]
            for continuation in continuations ?? [] {
                lines.append(continuation.prefixSHA256)
                lines.append(String(continuation.prefixCharacters))
                lines.append(PlaygroundTranscript.recordDigest(continuation.generation))
            }
            lines.append(text)
            return PlaygroundTranscript.sha256Hex(lines.joined(separator: "\n"))
        }

        /// The model wrote some of this turn: it generated it, or continued
        /// it.
        public var holdsModelText: Bool {
            origin == .generated || !(continuations ?? []).isEmpty
        }

        mutating func seal() { digest = computedDigest }

        /// The marks a reader should see beside the role.
        public var marks: [String] {
            var marks: [String] = []
            if origin == .seeded { marks.append("seeded") }
            if isEdited { marks.append("edited") }
            if !(continuations ?? []).isEmpty { marks.append("continued") }
            return marks
        }
    }

    // MARK: - What a generated turn records

    public struct Generation: Codable, Sendable, Equatable {
        public var generatedAt: String
        /// `site`, `url`, or `local`.
        public var target: String
        /// The saved site's id, for a `--site` turn.
        public var site: String?
        public var endpoint: String
        public var model: Model
        public var engine: Engine
        public var steering: Steering
        public var sampling: Sampling
        /// Digest of the roles and texts the model saw, in order.
        public var contextSHA256: String

        public struct Model: Codable, Sendable, Equatable {
            public var id: String
            public var revision: String?
            public var dtype: String?
            /// Where the model ran, as the engine names it (`cuda:0`, `mps`).
            public var device: String?
        }

        /// The engine that answered at the endpoint when the turn was
        /// asked for: its name, version, and role, and `buildCommit`, the
        /// commit on its disk at that moment. On a cluster that engine is
        /// the controller, and the commit on disk moves with a deploy, so
        /// neither says which build wrote the turn. `generatedBy` does.
        public struct Engine: Codable, Sendable, Equatable {
            public var name: String?
            public var version: String?
            public var buildCommit: String?
            public var role: String?
            /// The process that generated the turn, as it stamped itself
            /// when it started and named itself when the turn was done: on
            /// a cluster, the GPU session's worker. Nil where the engine
            /// did not say (an engine before 0.9.25, and every turn
            /// recorded before then), which is not a claim about the build.
            public var generatedBy: GeneratedBy?

            public struct GeneratedBy: Codable, Sendable, Equatable {
                public var name: String?
                public var version: String?
                public var role: String?
            }
        }

        public struct Sampling: Codable, Sendable, Equatable {
            public var temperature: Double
            public var maxTokens: Int
            public var promptMode: String
            public var systemPrompt: String?
            public var thinking: Bool
            /// The reasoning effort the turn was rendered at, as the engine
            /// said when the turn was done: an agent's own level as the
            /// model's template reads it (`off`, `on`, `low`, `medium`,
            /// `high`, or `xhigh`), or `on` or `off` for a turn rendered in
            /// raw completion, which carries no level. Nil where the engine
            /// did not say.
            public var reasoningEffort: String?
            /// False at a temperature above zero: the route takes no seed, so
            /// such a turn cannot be generated again exactly.
            public var repeatable: Bool
        }

        public struct Steering: Codable, Sendable, Equatable {
            /// `none`, `cells`, or `agent`.
            public var kind: String
            public var agent: Agent?
            /// `residualNorm` when a strength is a multiple of the residual
            /// norm at its layer, `raw` when it is the engine's raw
            /// coefficient. Absent when nothing steered.
            public var strengthUnits: String?
            public var bandWidth: Int?
            public var cells: [Cell]

            public static let none = Steering(kind: "none", cells: [])

            public struct Agent: Codable, Sendable, Equatable {
                public var name: String
                public var path: String
                public var sha256: String
            }

            public struct Cell: Codable, Sendable, Equatable {
                /// The vector as the engine names it.
                public var vector: String
                public var workspaceRelativeID: String?
                public var concept: String?
                public var tensorSHA256: String?
                public var sidecarSHA256: String?
                public var layer: Int
                /// The strength when adding. When ablating, the fraction of
                /// the direction removed (1 removes all of it).
                public var strength: Double
                /// `add` or `ablate`.
                public var mode: String
                /// An ablation's layers, when it names them.
                public var layers: [Int]?
                /// True for an ablation at every layer of the model.
                public var allLayers: Bool?
                /// `neutralMean` when the ablated direction was centered on
                /// the vector's stored neutral mean. Absent when it was not.
                public var centering: String?
            }
        }
    }

    // MARK: - Digests

    static func sha256Hex(_ text: String) -> String {
        SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// Digest of a generation record: its settings, as the file's own sorted
    /// JSON spells them.
    static func recordDigest(_ generation: Generation) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return (try? encoder.encode(generation)).map(sha256Hex) ?? "-"
    }

    /// A turn's text as the engine renders it: without the whitespace at its
    /// ends, by the rule of Python's `str.strip()`, which is what the engine
    /// applies. That is Unicode's White_Space property and the four
    /// information separators U+001C to U+001F.
    public static func rendered(_ text: String) -> String {
        func isSpace(_ scalar: Unicode.Scalar) -> Bool {
            scalar.properties.isWhitespace || (0x1C...0x1F).contains(scalar.value)
        }
        let scalars = text.unicodeScalars
        guard let first = scalars.firstIndex(where: { !isSpace($0) }),
            let last = scalars.lastIndex(where: { !isSpace($0) })
        else { return "" }
        return String(scalars[first...last])
    }

    /// Digest of a context: each turn's role and the digest of its text as
    /// the engine renders it.
    public static func contextDigest(_ context: [(role: Role, text: String)]) -> String {
        contextDigest(hashed: context.map { ($0.role, sha256Hex(rendered($0.text))) })
    }

    static func contextDigest(hashed context: [(role: Role, textSHA256: String)]) -> String {
        var lines = ["steerlab.playground.context.v1"]
        for turn in context {
            lines.append(turn.role.rawValue)
            lines.append(turn.textSHA256)
        }
        return sha256Hex(lines.joined(separator: "\n"))
    }

    /// The context the model sees when it writes the turn after `count` turns.
    public func context(upTo count: Int) -> [(role: Role, text: String)] {
        turns.prefix(count).map { ($0.role, $0.text) }
    }

    /// Turns (counted from 1) that were generated or continued under a
    /// context that has since changed: an earlier turn was edited after the
    /// model wrote this one.
    public var turnsWithChangedContext: [Int] {
        var changed: [Int] = []
        for (index, turn) in turns.enumerated() {
            let before = context(upTo: index).map {
                ($0.role, Self.sha256Hex(Self.rendered($0.text)))
            }
            // A turn's first generation saw the turns before it. Each
            // continuation saw those turns and the turn's own text so far.
            var seen: [String] = []
            if let generation = turn.generation {
                seen.append(generation.contextSHA256)
            }
            var expected = turn.generation == nil ? [] : [Self.contextDigest(hashed: before)]
            for continuation in turn.continuations ?? [] {
                seen.append(continuation.generation.contextSHA256)
                expected.append(
                    Self.contextDigest(
                        hashed: before + [(turn.role, continuation.prefixSHA256)]))
            }
            if seen != expected { changed.append(index + 1) }
        }
        return changed
    }

    // MARK: - Refusals

    public struct Refusal: Error, Equatable, Sendable {
        public enum Kind: String, Sendable {
            case notFound, unreadable, newerSchema, editedByHand, outsidePlayground
            case exists, turnOutOfRange, malformedTurn, nothingToContinue, emptyText
            /// Another command wrote the transcript after this one read it.
            case changedMeanwhile
        }
        public var kind: Kind
        public var reason: String
        public var repairAction: String
    }

    // MARK: - Where a transcript lives

    /// The file a `--transcript` value names.
    ///
    /// A bare name is a file in the workspace's `playground/` folder. A path
    /// that starts with `playground/` is read against the workspace, any other
    /// relative path against that folder, and an absolute path as it is. A
    /// name that does not end in `.json` gets it. Whatever was typed, the file
    /// must be inside the workspace's `playground/` folder: a transcript is
    /// never written under `runs/` or beside a study.
    ///
    /// "Inside" is judged by where the path leads, links followed, with `.`
    /// and `..` worked out first and a part that does not exist yet kept as
    /// typed (so a path is not judged by whether it exists). A link inside
    /// `playground/` that points out of it would otherwise carry a
    /// transcript to wherever it points. A full path in another spelling of
    /// the same folder (`/tmp/…` for `/private/tmp/…`) leads inside, and is
    /// answered in the workspace's own spelling.
    ///
    /// The `playground` folder itself is the workspace's own: where it is a
    /// link that leads somewhere else, nothing is kept through it.
    public static func location(for reference: String, workspaceRoot: URL) throws -> URL {
        let trimmed = reference.trimmingCharacters(in: .whitespacesAndNewlines)
        let root = lexical(workspaceRoot.path)
        let folder = root + [folderName]
        let folderPath = path(folder)
        let realFolder = leadsTo(folder)
        guard realFolder == leadsTo(root) + [folderName] else {
            throw Refusal(
                kind: .outsidePlayground,
                reason: "\(folderPath) is a link that leads to \(path(realFolder)). A "
                    + "playground transcript is kept in the workspace's own "
                    + "\(folderName)/ folder, so that it is never written under runs/ or "
                    + "beside a study, and nothing is read or written through the link.",
                repairAction: "Move the link away, so that \(folderPath) is a folder of "
                    + "the workspace (the next transcript makes it), and move into it "
                    + "the transcripts to keep.")
        }
        guard !trimmed.isEmpty else {
            throw Refusal(
                kind: .outsidePlayground, reason: "The transcript's name is empty.",
                repairAction: "Pass --transcript <name>; the file is kept in "
                    + "\(folderPath).")
        }
        var typed: String
        if trimmed.hasPrefix("/") {
            typed = trimmed
        } else if trimmed.hasPrefix(folderName + "/") {
            typed = path(root) + "/" + trimmed
        } else {
            typed = folderPath + "/" + trimmed
        }
        // `steer0.3` is a name with a dot in it, not a file of type `.3`.
        if !typed.lowercased().hasSuffix(".json") { typed += ".json" }
        let components = lexical(typed)
        let file = path(components)
        // A name that is nothing but dots, or that ends at a folder (`.`,
        // `playground/`), would make a hidden file with no name of its own.
        let named = components.last ?? ""
        guard named.dropLast(".json".count).contains(where: { $0 != "." }) else {
            throw Refusal(
                kind: .outsidePlayground,
                reason: "\"\(trimmed)\" names a folder, not a transcript.",
                repairAction: "Pass --transcript <name>; the file is kept in "
                    + "\(folderPath) as <name>.json.")
        }
        func outside(_ place: String) -> Refusal {
            Refusal(
                kind: .outsidePlayground,
                reason: "A playground transcript is kept in the workspace's "
                    + "\(folderName)/ folder, and \(place) is outside it. A transcript "
                    + "is exploratory, so it is never written under runs/ or beside a study.",
                repairAction: "Pass --transcript <name> (for \(folderPath)/<name>.json), "
                    + "or a path inside \(folderPath).")
        }
        let typedInside =
            components.count > folder.count
            && Array(components.prefix(folder.count)) == folder
        // Where the path leads, links followed.
        let realFile = leadsTo(components)
        guard realFile.count > realFolder.count,
            Array(realFile.prefix(realFolder.count)) == realFolder
        else {
            throw typedInside
                ? outside("\(file) leads, through a link, to \(path(realFile)), which")
                : outside(file)
        }
        if typedInside { return URL(filePath: file) }
        // Another spelling of the folder: the same file, named as the
        // workspace names it.
        return URL(filePath: path(folder + realFile.dropFirst(realFolder.count)))
    }

    /// A path's components with `.` and `..` worked out, reading nothing
    /// from the disk. A `..` at the root stays at the root.
    static func lexical(_ path: String) -> [String] {
        var components: [String] = []
        for component in path.split(separator: "/", omittingEmptySubsequences: true) {
            switch component {
            case ".": continue
            case "..": if !components.isEmpty { components.removeLast() }
            default: components.append(String(component))
            }
        }
        return components
    }

    static func path(_ components: [String]) -> String {
        "/" + components.joined(separator: "/")
    }

    /// Where a path leads once every link in it is followed, read one
    /// component at a time. A link is followed whether or not what it points
    /// at is there, so a link to a file that does not exist yet still leads
    /// where it says; a part of the path that does not exist is kept as
    /// typed. Two paths are compared after both went through this, so a
    /// spelling that is itself a link (`/var`, `/tmp`) reads the same on both
    /// sides. Letter case is not worked out: on a volume that ignores case, a
    /// path typed in another case is a different path here, and is refused
    /// where it is the path that has to lead inside. Links that lead round
    /// in a circle lead to the root, which is inside nothing.
    static func leadsTo(_ components: [String]) -> [String] {
        var pending = components
        var resolved: [String] = []
        var followed = 0
        while !pending.isEmpty {
            let next = pending.removeFirst()
            if next == "." { continue }
            if next == ".." {
                if !resolved.isEmpty { resolved.removeLast() }
                continue
            }
            guard
                let destination = try? FileManager.default.destinationOfSymbolicLink(
                    atPath: path(resolved + [next]))
            else {
                resolved.append(next)
                continue
            }
            followed += 1
            guard followed <= 64 else { return [] }
            if destination.hasPrefix("/") { resolved = [] }
            pending =
                destination.split(separator: "/", omittingEmptySubsequences: true).map(String.init)
                + pending
        }
        return resolved
    }

    /// The path a reader is shown: inside the workspace, from its root.
    public static func displayPath(_ url: URL, workspaceRoot: URL) -> String {
        let root = lexical(workspaceRoot.path)
        let file = lexical(url.path)
        guard file.count > root.count, Array(file.prefix(root.count)) == root else {
            return path(file)
        }
        return file.dropFirst(root.count).joined(separator: "/")
    }

    // MARK: - Reading and writing

    /// Read a transcript and check every turn. A missing file is `notFound`.
    public static func load(_ url: URL) throws -> PlaygroundTranscript {
        try read(url).transcript
    }

    /// A transcript and the bytes it was read from: one reading of the file.
    /// The bytes are what a later write names as the file it expects to
    /// replace (`Expected.bytes`), and what a branch records as its source.
    public typealias Reading = (transcript: PlaygroundTranscript, bytes: Data)

    /// One reading of the file. A missing file is `notFound`.
    public static func read(_ url: URL) throws -> Reading {
        guard let reading = try readIfPresent(url) else {
            throw Refusal(
                kind: .notFound, reason: "There is no transcript at \(url.path).",
                repairAction: "Start one with `steerlab-cli playground say` or "
                    + "`playground seed`, which create the transcript they are given.")
        }
        return reading
    }

    /// One reading of the file, or nil where there is no file. Whether the
    /// file is there is learned from the read itself, so a file that comes
    /// or goes between a look and a read is not read as the other case.
    public static func readIfPresent(_ url: URL) throws -> Reading? {
        let data: Data
        do { data = try Data(contentsOf: url) } catch let error as CocoaError
            where error.code == .fileReadNoSuchFile || error.code == .fileNoSuchFile
        {
            return nil
        } catch {
            throw Refusal(
                kind: .unreadable,
                reason: "The transcript at \(url.path) could not be read "
                    + "(\(error.localizedDescription)).",
                repairAction: "Check the file's permissions, then run the command again.")
        }
        struct Header: Decodable {
            var kind: String?
            var schemaVersion: Int?
        }
        let header = try? JSONDecoder().decode(Header.self, from: data)
        guard let header, header.kind == kind, let version = header.schemaVersion else {
            throw Refusal(
                kind: .unreadable,
                reason: "\(url.path) is not a playground transcript: it does not carry "
                    + "the kind \(kind) and a schema version.",
                repairAction: "Name a transcript the playground verbs wrote, or start a "
                    + "new one with `steerlab-cli playground say`.")
        }
        guard version <= currentSchemaVersion else {
            throw Refusal(
                kind: .newerSchema,
                reason: "The transcript at \(url.path) was written by a newer SteerLab "
                    + "(schema \(version); this copy reads up to \(currentSchemaVersion)).",
                repairAction: "Update SteerLab (steerlab-cli install update-plan), then "
                    + "run the command again.")
        }
        let transcript: PlaygroundTranscript
        do { transcript = try JSONDecoder().decode(PlaygroundTranscript.self, from: data) } catch {
            throw Refusal(
                kind: .unreadable,
                reason: "The transcript at \(url.path) could not be read as a playground "
                    + "transcript (\(error)).",
                repairAction: "The file was changed outside the playground verbs. Branch "
                    + "from an earlier copy, or start a new transcript.")
        }
        try transcript.validate(path: url.path)
        return (transcript, data)
    }

    /// The file says it is exploratory, and every turn is well formed and
    /// matches its digest.
    public func validate(path: String) throws {
        guard exploratory else {
            throw Refusal(
                kind: .editedByHand,
                reason: "\(path) says `exploratory: false`. The playground verbs "
                    + "always write true, since a transcript is never a study's "
                    + "evidence, so the file was changed outside them.",
                repairAction: "Put `exploratory` back to true. To use a setting in a "
                    + "study, create an agent with the vector, layer, and strength "
                    + "recorded here, and use the study lifecycle.")
        }
        for (index, turn) in turns.enumerated() {
            let number = index + 1
            let wellFormed: Bool
            let continued = !(turn.continuations ?? []).isEmpty
            switch (turn.role, turn.origin) {
            case (.user, .typed):
                wellFormed = turn.generation == nil && turn.firstVersion == nil && !continued
            case (.assistant, .generated):
                wellFormed =
                    turn.generation != nil && (turn.firstVersion == nil || turn.isEdited)
            case (.assistant, .seeded):
                // A seeded turn has a first version only where the model
                // continued it and the turn was edited afterwards.
                wellFormed =
                    turn.generation == nil
                    && (turn.firstVersion == nil || (turn.isEdited && continued))
            default: wellFormed = false
            }
            // No turn is empty, and a turn that holds nothing the model
            // wrote is held as the engine renders it. The verbs write
            // nothing else.
            guard wellFormed, !Self.rendered(turn.text).isEmpty,
                turn.holdsModelText || turn.text == Self.rendered(turn.text)
            else {
                throw Refusal(
                    kind: .malformedTurn,
                    reason: "Turn \(number) of \(path) is marked \(turn.origin.rawValue) "
                        + "for a \(turn.role.rawValue) turn, or carries a generation "
                        + "record, a first version, or a continuation that does not "
                        + "belong to it, or its text is empty or has whitespace at its "
                        + "ends that the verbs never keep. The playground verbs never "
                        + "write that, so the file was changed outside them.",
                    repairAction: "Branch from an earlier copy of the transcript, or "
                        + "start a new one.")
            }
            guard turn.digest == turn.computedDigest else {
                throw Refusal(
                    kind: .editedByHand,
                    reason: "Turn \(number) of \(path) no longer matches its digest: its "
                        + "role, marks, recorded settings, or text were changed in the "
                        + "file outside the playground verbs. Text that someone wrote "
                        + "could otherwise pass for text the model generated.",
                    repairAction: "Put the turn back as it was, then change it with "
                        + "`steerlab-cli playground edit --transcript <file> --turn "
                        + "\(number) --text <text>`, which marks it as edited and keeps "
                        + "its first version.")
            }
        }
    }

    /// The file's bytes: sorted keys, so two writes of one transcript agree.
    public func encoded() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        var data = try encoder.encode(self)
        data.append(Data("\n".utf8))
        return data
    }

    /// What the file has to be for a write to go ahead: what the writer
    /// found when it read. A command reads the whole transcript, changes its
    /// copy, and writes the whole copy back, and between the two (a
    /// generation can take minutes) another command may have written. The
    /// write is made only over the file the writer read.
    public enum Expected: Sendable, Equatable {
        /// No file was there. The write creates it and never replaces one.
        case absent
        /// The file held these bytes.
        case bytes(Data)
    }

    /// Write the transcript in one step, over the file `expected` describes
    /// and no other. Where another command has written since (the file
    /// holds other bytes, has appeared, or is gone), nothing is written and
    /// the refusal is `changedMeanwhile`; for a branch (`branch: true`,
    /// which expects no file) a file that is there is `exists`, as a branch
    /// never overwrites. The check and the write are made together under a
    /// lock every playground verb takes, kept beside the workspace's other
    /// locks and never held while a model generates.
    public func save(
        to url: URL, expecting expected: Expected, workspaceRoot: URL, branch: Bool = false
    ) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        // The header is the verbs' own on every write.
        var written = self
        written.kind = Self.kind
        written.exploratory = true
        written.notice = Self.notice
        let data = try written.encoded()
        try Self.withLock(on: url, workspaceRoot: workspaceRoot) {
            let exists = Refusal(
                kind: .exists,
                reason: "There is already a file at \(url.path), and a branch never "
                    + "overwrites a transcript.",
                repairAction: "Choose another name for --to.")
            let changed = Refusal(
                kind: .changedMeanwhile,
                reason: "The transcript at \(url.path) was written by another command "
                    + "after this one read it, so this command's copy was not written "
                    + "over it.",
                repairAction: "Run the command again: it reads the transcript as it "
                    + "is now.")
            let current: Data?
            do { current = try Data(contentsOf: url) } catch let error as CocoaError
                where error.code == .fileReadNoSuchFile || error.code == .fileNoSuchFile
            {
                current = nil
            }
            switch expected {
            case .bytes(let read):
                guard current == read else { throw changed }
                try data.write(to: url, options: .atomic)
            case .absent:
                guard current == nil else { throw branch ? exists : changed }
                try Self.create(url, holding: data, orThrow: branch ? exists : changed)
            }
        }
    }

    /// Put `data` at `url` only where no file is there, in one step: the
    /// bytes are written beside it and linked into place, which the system
    /// refuses where the name is taken, whoever took it. On a volume that
    /// has no links, the file is moved into place under the verbs' lock.
    private static func create(_ url: URL, holding data: Data, orThrow taken: Refusal) throws {
        let staged = url.deletingLastPathComponent().appending(
            component: ".\(url.lastPathComponent).\(UUID().uuidString).tmp")
        // Before the write, so a write that fails part way leaves nothing.
        defer { try? FileManager.default.removeItem(at: staged) }
        try data.write(to: staged)
        if link(staged.path, url.path) == 0 { return }
        if errno == EEXIST {
            // A link that leads to no file read as "no transcript", and its
            // name is taken all the same. Running the command again would
            // meet it again, so it is said for what it is.
            if (try? FileManager.default.destinationOfSymbolicLink(atPath: url.path)) != nil,
                !FileManager.default.fileExists(atPath: url.path)
            {
                throw Refusal(
                    kind: .unreadable,
                    reason: "\(url.path) is a link that leads to no file, so there is "
                        + "no transcript to read there and none was written through it.",
                    repairAction: "Remove the link, or give the transcript another name.")
            }
            throw taken
        }
        guard !FileManager.default.fileExists(atPath: url.path) else { throw taken }
        try FileManager.default.moveItem(at: staged, to: url)
    }

    /// Run `operation` while holding the transcript's lock: a file under the
    /// workspace's `.steerlab/playground-locks/`, named by the transcript's
    /// path, as a manifest's lock is. Held for a check and a write, never
    /// for a generation.
    static func withLock<T>(
        on url: URL, workspaceRoot: URL, _ operation: () throws -> T
    ) throws -> T {
        let directory = workspaceRoot.appending(components: ".steerlab", "playground-locks")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        // Locks are this machine's running state, not part of a workspace
        // that is shared or committed.
        let ignore = directory.appending(component: ".gitignore")
        if !FileManager.default.fileExists(atPath: ignore.path) {
            try? Data("*\n".utf8).write(to: ignore)
        }
        // Letter case is folded: on a volume that ignores case, two
        // spellings of one name are one file and must take one lock. On a
        // volume that keeps case, two files that differ only in case share
        // a lock, which costs a moment's wait and nothing else.
        let name = sha256Hex(path(leadsTo(lexical(url.path))).lowercased())
        let descriptor = open(
            directory.appending(component: name + ".lock").path, O_CREAT | O_RDWR,
            mode_t(0o600))
        guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        defer { close(descriptor) }
        guard flock(descriptor, LOCK_EX) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        defer { flock(descriptor, LOCK_UN) }
        return try operation()
    }

    // MARK: - Operations

    /// A turn a person wrote, as the file holds it: as the engine renders
    /// it. Empty text is refused, since the engine leaves such a turn out.
    private static func written(_ text: String) throws -> String {
        let text = rendered(text)
        guard !text.isEmpty else {
            throw Refusal(
                kind: .emptyText, reason: "The turn's text is empty.",
                repairAction: "Pass --text <text>, or --text-file <file> for a longer "
                    + "or multi-line turn.")
        }
        return text
    }

    /// Whether the model wrote anything the engine would render. A turn of
    /// nothing, or of whitespace alone, is left out of every later context,
    /// so it is not recorded as a turn.
    public static func isEmptyAnswer(_ text: String) -> Bool { rendered(text).isEmpty }

    /// Add a turn a researcher wrote. An assistant turn added this way is
    /// marked `seeded`. The whitespace at the text's ends is not kept.
    public mutating func appendWritten(role: Role, text: String) throws {
        var turn = Turn(
            role: role, origin: role == .user ? .typed : .seeded,
            text: try Self.written(text), digest: "")
        turn.seal()
        turns.append(turn)
    }

    /// Add a turn the model generated, as the model wrote it. An empty one
    /// is refused (`isEmptyAnswer`).
    public mutating func appendGenerated(text: String, generation: Generation) throws {
        guard !Self.isEmptyAnswer(text) else {
            throw Refusal(
                kind: .emptyText, reason: "The model wrote nothing.",
                repairAction: "Nothing was recorded. Generate the turn again.")
        }
        var turn = Turn(
            role: .assistant, origin: .generated, text: text, generation: generation,
            digest: "")
        turn.seal()
        turns.append(turn)
    }

    /// The last turn, when the model can continue it from the middle.
    public func turnToContinue() throws -> Turn {
        guard let last = turns.last, last.role == .assistant else {
            throw Refusal(
                kind: .nothingToContinue,
                reason: "The transcript does not end with an assistant turn, so there "
                    + "is nothing to continue from the middle of a turn.",
                repairAction: "Add the start of the turn with `steerlab-cli playground "
                    + "seed --role assistant --text <text>`, then run `playground say "
                    + "--continue` again. Without --continue, `playground say` answers "
                    + "the last user turn.")
        }
        return last
    }

    /// Record that the model continued the last assistant turn. The model
    /// continued the turn as the engine rendered it, so the turn's text
    /// becomes that prefix and then what the model wrote. An empty
    /// continuation is refused (`isEmptyAnswer`).
    public mutating func continueLast(with continuation: String, generation: Generation) throws {
        var last = try turnToContinue()
        guard !Self.isEmptyAnswer(continuation) else {
            throw Refusal(
                kind: .emptyText, reason: "The model wrote nothing.",
                repairAction: "Nothing was recorded. Continue the turn again.")
        }
        let prefix = Self.rendered(last.text)
        var continuations = last.continuations ?? []
        continuations.append(
            Continuation(
                prefixSHA256: Self.sha256Hex(prefix),
                prefixCharacters: prefix.unicodeScalars.count,
                generation: generation))
        last.continuations = continuations
        last.text = prefix + continuation
        last.seal()
        turns[turns.count - 1] = last
    }

    private func requireTurn(_ number: Int, path: String) throws {
        guard number >= 1, number <= turns.count else {
            throw Refusal(
                kind: .turnOutOfRange,
                reason: turns.isEmpty
                    ? "The transcript at \(path) has no turns, so there is no turn \(number)."
                    : "The transcript at \(path) has turns 1 to \(turns.count), and "
                        + "\(number) is not one of them.",
                repairAction: "See the turns and their numbers with `steerlab-cli "
                    + "playground show --transcript <file>`.")
        }
    }

    /// Change a turn's text. The turn is marked `edited`. A turn that holds
    /// something the model wrote (a generated turn, or a seeded one the model
    /// continued) keeps its first version. The whitespace at the new text's
    /// ends is not kept. Returns false when the text is what the turn
    /// already says.
    @discardableResult
    public mutating func edit(turn number: Int, text: String, path: String) throws -> Bool {
        try requireTurn(number, path: path)
        let text = try Self.written(text)
        var turn = turns[number - 1]
        // A turn the model wrote is held as the model wrote it, with any
        // whitespace at its ends, and the engine renders it without. Text
        // that differs from it only there is the same turn to the model, so
        // it is not an edit.
        guard Self.rendered(turn.text) != text else { return false }
        if turn.holdsModelText, turn.firstVersion == nil {
            turn.firstVersion = FirstVersion(text: turn.text)
        }
        turn.text = text
        turn.edited = true
        turn.seal()
        turns[number - 1] = turn
        return true
    }

    /// A new transcript that ends at `number` and names where it came from.
    public func branch(
        through number: Int, source: String, sourceFileSHA256: String, path: String
    ) throws -> PlaygroundTranscript {
        try requireTurn(number, path: path)
        return PlaygroundTranscript(
            branchedFrom: BranchOrigin(
                transcript: source, turn: number, fileSHA256: sourceFileSHA256),
            turns: Array(turns.prefix(number)))
    }
}
