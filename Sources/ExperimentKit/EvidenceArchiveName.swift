import Foundation

/// Which of a run's evidence archives is its evidence.
///
/// The rule is the engine's, stated in
/// `Server/steerlab_server/experiment/evidence_archives.py`, and this is the
/// app's one copy of it:
///
/// > A run's evidence is its complete archive of the highest generation.
/// > The packager's own archive, `<run>.evidence-bundle.tar.gz`, is
/// > generation 0, and `<run>.repaired-<n>.evidence-bundle.tar.gz`, which
/// > a repair publishes beside an archive it found stale, is generation n.
/// > Every complete archive of the same run and a lower generation is
/// > superseded: it stays on the server untouched, and is offered as the
/// > run's evidence nowhere. A partial archive (`<run>.partial.…`) is a failure's record:
/// > it is what the run has only where there is no complete archive, and
/// > it is neither superseded nor does it supersede.
/// >
/// > Whatever its generation, an archive is an archive of `<run>`: the
/// > run's id never carries `.repaired-<n>`.
///
/// The engine applies the rule in both of its listings, and the app takes
/// the engine's answer where there is one. This copy is for an engine that
/// gives none, and for the two readers that are handed file names: the
/// Results import from a server run, and the housekeeping list. Both
/// languages are held to one set of cases,
/// `Tests/ExperimentKitTests/Fixtures/evidence-archives/`. A reader that
/// has the run's job record needs none of this: the record names the
/// archive, and its digest.
public enum EvidenceArchiveName {
    public static let suffix = ".evidence-bundle.tar.gz"

    /// What an evidence archive's file name says.
    public struct Parsed: Equatable, Sendable {
        public var runId: String
        public var isPartial: Bool
        public var generation: Int
    }

    /// Nil for a name that is not an evidence archive's.
    public static func parse(_ fileName: String) -> Parsed? {
        guard fileName.hasSuffix(suffix), fileName.count > suffix.count else { return nil }
        let stem = String(fileName.dropLast(suffix.count))
        let partial = ".partial"
        if stem.hasSuffix(partial), stem.count > partial.count {
            return Parsed(
                runId: String(stem.dropLast(partial.count)), isPartial: true, generation: 0)
        }
        // `repaired-1` and up, written without a leading zero: exactly what
        // the engine writes, so no other name is read as one.
        if let marker = stem.range(of: ".repaired-", options: .backwards),
            marker.lowerBound > stem.startIndex
        {
            let digits = stem[marker.upperBound...]
            if let first = digits.first, first != "0",
                digits.allSatisfy({ ("0"..."9").contains($0) }),
                let generation = Int(digits)
            {
                return Parsed(
                    runId: String(stem[..<marker.lowerBound]), isPartial: false,
                    generation: generation)
            }
        }
        return Parsed(runId: stem, isPartial: false, generation: 0)
    }

    /// Of the file names in ONE run directory, the archive that is the
    /// run's evidence; nil when it has none.
    public static func evidence(in files: [String]) -> String? {
        let archives = files.compactMap { name in parse(name).map { (name: name, said: $0) } }
        let complete = archives.filter { !$0.said.isPartial }
        if let highest = complete.map(\.said.generation).max() {
            return complete.filter { $0.said.generation == highest }.map(\.name).min()
        }
        return archives.filter(\.said.isPartial).map(\.name).min()
    }

    /// The complete archives in one directory that a later one of the SAME
    /// run supersedes. Archives of different runs that happen to share a
    /// directory say nothing about one another.
    public static func superseded(in files: [String]) -> [String] {
        let complete = files.compactMap { name in parse(name).map { (name: name, said: $0) } }
            .filter { !$0.said.isPartial }
        var highest: [String: Int] = [:]
        for archive in complete {
            highest[archive.said.runId] = max(
                highest[archive.said.runId] ?? 0, archive.said.generation)
        }
        return complete.filter { $0.said.generation < (highest[$0.said.runId] ?? 0) }
            .map(\.name).sorted()
    }
}
