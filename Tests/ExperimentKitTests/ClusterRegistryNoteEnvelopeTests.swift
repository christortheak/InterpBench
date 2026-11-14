import Foundation
import Testing

@testable import ExperimentKit

/// The first `cluster` verb to run on a machine absorbs the older site stores
/// into the Sites registry, and says what it moved. That line was printed
/// before the verb's own output, which with `--json` means stderr: the one
/// invocation that moved a researcher's sites said nothing about it in its
/// document. The defect of public issue #20, found while reading every verb
/// for it.
struct ClusterRegistryNoteEnvelopeTests {

    private func legacyRegistry() throws -> Data {
        try JSONEncoder().encode([
            ClusterConnectionStore.ServerEntry(
                name: "Example Cluster", urlString: "http://127.0.0.1:8726",
                site: ClusterJSONHarness.exampleSite)
        ])
    }

    @Test func withJSONTheMoveIsAnAdvisoryInTheDocument() async throws {
        let harness = try ClusterJSONHarness.make(
            "registry-note-json", legacyRegistry: try legacyRegistry())
        let emitted = EmittedLines()
        let outcome = await harness.runner.run(
            ClusterCLIInvocation(verb: .sitesList, json: true)) { emitted.record($0) }
        #expect(outcome.exitCode == 0)
        let note = try #require(outcome.envelope.advisories?.first)
        #expect(note.hasPrefix("site registry: migrated 1 cluster site(s) into the Sites registry"))
        #expect(note.contains("added: example-cluster"))
        // It is still said on the diagnostic channel, as before.
        #expect(emitted.lines == [note])
        #expect(outcome.envelope.sites?.map(\.id) == ["example-cluster"])

        // Once: the next verb has nothing to report.
        let again = await harness.runner.run(
            ClusterCLIInvocation(verb: .sitesList, json: true)) { emitted.record($0) }
        #expect(again.envelope.advisories == nil)
        #expect(emitted.lines.count == 1)
    }

    @Test func inTextModeItIsPrintedOnceNotTwice() async throws {
        let harness = try ClusterJSONHarness.make(
            "registry-note-text", legacyRegistry: try legacyRegistry())
        let emitted = EmittedLines()
        let outcome = await harness.runner.run(
            ClusterCLIInvocation(verb: .sitesList)) { emitted.record($0) }
        // Printed before the verb's output …
        #expect(emitted.lines.count == 1)
        #expect(emitted.lines[0].hasPrefix("site registry: migrated 1 cluster site(s)"))
        // … and so not again as an ADVISORY line under it.
        #expect(outcome.envelope.advisories == nil)
        #expect(!ClusterCLIRenderer.humanText(outcome.envelope).contains("site registry:"))
    }
}
