import Foundation

/// How a study's run folders are named, and which of them is the newest.
///
/// The one writer (`VectorCatalog.makeUniqueRunDirectory`; the server's
/// `paths.make_unique_run_directory`) names a folder
/// `<stamp>-exp-<study>-<kind>` and adds `-2`, `-3`, … when that name is
/// taken in the same millisecond. So the number is the order the folders were
/// made in, and it is compared as a number: the plain name is the first folder
/// of its millisecond and counts as 1, and `-run-10` is newer than `-run-2`.
///
/// Review finding (December 2026): the readers that choose a study's newest
/// run sorted the names as text, which puts `-run-10` below `-run-2`, and the
/// server's analysis did not admit a numbered name at all while its export
/// did, so two standard requests for a study's newest completed run read
/// different runs. The readers that pick a study's newest run
/// (`StudyAnalysisRepository.newestCompletedRun`, `StudyResultRepository.list`)
/// and the newest folder of a task (`ExperimentStore.newestRunDirectory`) ask
/// this type.
///
/// The stamp is a UTC time to the millisecond, and the two engines spell it
/// differently (this engine `2026-10-04T000000000Z`, the server
/// `20261004T000000000`). It is compared as its time (`stampTime`), so a run
/// made here and a run made on the server stand in the order they were made
/// in. Compared as text, as it was, every run made on the server stood above
/// every run made here in the same year.
///
/// Server twin: `source_snapshot.run_order`, `newest_first`, and
/// `RUN_KINDS_ANALYZED` (Server/steerlab_server/experiment/
/// source_snapshot.py), held to one contract by
/// `Tests/Fixtures/cross-engine/run-selection.json`.
enum StudyRunName {
    /// The last part of a study run's folder name. The server names a panel
    /// (multi-agent) run the same way.
    static let ordinaryRun = "run"

    /// The last part of the name this engine gives a panel (multi-agent) run
    /// (`ExperimentTasks.prepareMultiAgentRun`).
    static let macPanelRun = "multi-agent-run"

    /// The kinds of run a verb reads when no run is named
    /// (`StudyAnalysisRepository.newestCompletedRun`: analyze, evaluate, and
    /// rescore-style). Ordinary runs only, so a panel run made by this engine
    /// is analyzed only when it is named, and the server's analysis does the
    /// same. A results export, which the Python client carries out for both
    /// command lines and the app, admits this engine's panel runs too
    /// (`source_snapshot.RUN_KINDS_EXPORTED`). The difference is older than
    /// this type and is kept as it was; it is declared here, and pinned by
    /// the shared fixture, so that changing it is a decision.
    static let analyzedKinds = [ordinaryRun]

    /// `text` with the stamp it begins with written one way, so that two
    /// stamps compare as text in the order of their times: the year, month,
    /// day, hour, minute, second, and millisecond as seventeen digits, for
    /// either spelling an engine writes (`2026-10-04T000000000Z`, or the
    /// server's `20261004T000000000`). The stamp must end where the text
    /// ends or at a hyphen. Text that begins with neither spelling is
    /// returned as it is, and so is compared as its text. Server twin:
    /// `source_snapshot.stamp_time`.
    static func stampTime(_ text: String) -> String {
        guard
            let match = leadingStamp.firstMatch(
                in: text, range: NSRange(text.startIndex..., in: text)),
            let whole = Range(match.range, in: text)
        else { return text }
        let digits = (1..<match.numberOfRanges)
            .compactMap { Range(match.range(at: $0), in: text) }
            .map { String(text[$0]) }
            .joined()
        return digits + text[whole.upperBound...]
    }

    /// A stamp in either engine's spelling, at the start of a name.
    private static let leadingStamp = try! NSRegularExpression(
        pattern: "\\A(?:([0-9]{4})([0-9]{2})([0-9]{2})T([0-9]{9})"
            + "|([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{9})Z)(?=-|\\z)")

    /// Where a folder name stands among a study's runs: the time of its
    /// stamp, then its number in the millisecond as a number, then its text,
    /// so two names never stand in the same place.
    struct Order: Comparable {
        let stamp: String
        let number: Int
        let name: String

        static func < (lhs: Order, rhs: Order) -> Bool {
            if lhs.stamp != rhs.stamp { return lhs.stamp < rhs.stamp }
            if lhs.number != rhs.number { return lhs.number < rhs.number }
            return lhs.name < rhs.name
        }
    }

    /// The names among `names` that are runs of `study`, newest first. A name
    /// that is not a run of one of the admitted kinds is left out.
    static func newestFirst(
        _ names: [String], study: String, kinds: [String] = analyzedKinds
    ) -> [String] {
        guard let pattern = runName(study: study, kinds: kinds) else { return [] }
        return names.compactMap { order(of: $0, matching: pattern) }
            .sorted(by: >)
            .map(\.name)
    }

    /// The folders among `folders` that are runs of `study`, newest first,
    /// each as it was given (`newestFirst(_:study:kinds:)` over their names).
    static func newestFirst(
        _ folders: [URL], study: String, kinds: [String] = analyzedKinds
    ) -> [URL] {
        let byName = Dictionary(
            folders.map { ($0.lastPathComponent, $0) }, uniquingKeysWith: { first, _ in first })
        return newestFirst(Array(byName.keys), study: study, kinds: kinds)
            .compactMap { byName[$0] }
    }

    /// The whole name of a run of `study`: the stamp, the study, one of the
    /// admitted kinds, and the number, when the name has one.
    private static func runName(study: String, kinds: [String]) -> NSRegularExpression? {
        let admitted = kinds.map(NSRegularExpression.escapedPattern(for:))
            .joined(separator: "|")
        return try? NSRegularExpression(
            pattern: "^(.*)-exp-\(NSRegularExpression.escapedPattern(for: study))"
                + "-(?:\(admitted))(?:-([0-9]+))?\\z",
            options: [.dotMatchesLineSeparators])
    }

    /// The place of `name` among the study's runs, or nil when it is not the
    /// name of one.
    private static func order(of name: String, matching pattern: NSRegularExpression) -> Order? {
        guard
            let match = pattern.firstMatch(
                in: name, range: NSRange(name.startIndex..., in: name)),
            let stamp = Range(match.range(at: 1), in: name)
        else { return nil }
        let number = Range(match.range(at: 2), in: name).map { Int(name[$0]) ?? .max } ?? 1
        return Order(stamp: stampTime(String(name[stamp])), number: number, name: name)
    }

    /// Whether the folder named `lhs` is newer than the one named `rhs`, for
    /// a list that holds every stage of a study (runs, validations, analyses)
    /// and for the folders of one stage. The number a name ends with
    /// (`-2`, `-10`) is its number in the millisecond; the rest of the name
    /// begins with the stamp, which is compared as its time (`stampTime`),
    /// and what follows the stamp is compared as text.
    static func isNewer(_ lhs: String, than rhs: String) -> Bool {
        let (left, right) = (numbered(lhs), numbered(rhs))
        let (leftBase, rightBase) = (stampTime(String(left.base)), stampTime(String(right.base)))
        if leftBase != rightBase { return leftBase > rightBase }
        if left.number != right.number { return left.number > right.number }
        return lhs > rhs
    }

    /// A folder name without the number it ends with, and that number (1 for
    /// a name that ends with none).
    private static func numbered(_ name: String) -> (base: Substring, number: Int) {
        guard let dash = name.lastIndex(of: "-") else { return (name[...], 1) }
        let digits = name[name.index(after: dash)...]
        guard !digits.isEmpty, digits.allSatisfy({ ("0"..."9").contains($0) }) else {
            return (name[...], 1)
        }
        return (name[..<dash], Int(digits) ?? .max)
    }
}
