import Foundation
import Testing

@testable import ExperimentKit

/// `CarriedSelection` on its own: what is kept, how it is spelled, and when it
/// is let go. The sequences with the real Python engine are in
/// `SelectionCarryCrossEngineTests`.
@Suite(.serialized) struct CarriedSelectionTests {

    /// A block with something unmodelled at every depth, and every spelling
    /// Python writes that a Swift encoder would not.
    static let block = """
        {"control": null, "sweepRun": "s", "devPromptsHash": "d",
         "criterion": {"objective": {"metric": "judgeScore", "later": 2.0,
           "judges": [{"name": "a", "kind": "claude", "provider": null},
                      {"name": "b", "kind": "local", "panel": {"seat": 1}}]}},
         "winningCell": {"layer": 2, "alpha": 1.0, "units": "norm"},
         "metrics": {"batteryAccuracy": 1.0, "judgeScore": 0.30000000000000004},
         "devAnswers": {"answered": 3, "generations": 3.0},
         "note": "a \\"quoted\\" 1.0, a \\\\ and é / 2e5",
         "big": 9007199254740993, "bigger": 184467440737095516160, "small": 1e-07,
         "large": 1e+16, "minus": -0.0, "nothing": null, "yes": true,
         "cells": [{"alpha": 1.0}, null, [1, 1.0, false]]}
        """

    private func compact(_ data: Data) throws -> String {
        // Whitespace outside strings only, and the encoder's escaped slash.
        var out = ""
        var inString = false
        var escaped = false
        for character in String(decoding: data, as: UTF8.self) {
            if inString || !character.isWhitespace { out.append(character) }
            if escaped { escaped = false } else if character == "\\" { escaped = inString }
            else if character == "\"" { inString.toggle() }
        }
        return out.replacingOccurrences(of: "\\/", with: "/")
    }

    private func write(_ selection: String) throws -> URL {
        _ = try ExperimentStore.create(name: "study", description: "", modelID: "test/model")
        let url = ExperimentStore.manifestURL("study")
        var text = try String(contentsOf: url, encoding: .utf8)
        let empty = try #require(
            text.range(of: #""conditions" : \[\s*\]"#, options: .regularExpression))
        text.replaceSubrange(empty, with: """
            "conditions" : [{"name": "fear-recommended", "bandWidth": 1, "alphaInNormUnits": true,
              "slots": [{"concept": "fear", "layer": 2, "alpha": 1.0}], "selection": \(selection)}]
            """)
        try text.write(to: url, atomically: true, encoding: .utf8)
        return url
    }

    @Test func aSaveKeepsEveryKeyAndSpelling() throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "carried-selection") { _ in
            let url = try write(Self.block)
            try ExperimentStore.updateDraft(name: "study") { $0.maxTokens = 256 }
            let first = try Data(contentsOf: url)
            let text = try compact(first)
            for piece in [
                #""alpha":1.0,"layer":2,"units":"norm""#, #""batteryAccuracy":1.0"#,
                #""judgeScore":0.30000000000000004"#, #""later":2.0"#,
                #"{"kind":"claude","name":"a","provider":null}"#,
                #"{"kind":"local","name":"b","panel":{"seat":1}}"#,
                #""devAnswers":{"answered":3,"generations":3.0}"#,
                #""note":"a \"quoted\" 1.0, a \\ and é / 2e5""#,
                #""big":9007199254740993"#, #""bigger":184467440737095516160"#,
                #""small":1e-07"#, #""large":1e+16"#, #""minus":-0.0"#, #""nothing":null"#,
                #""yes":true"#, #""control":null"#, #""cells":[{"alpha":1.0},null,[1,1.0,false]]"#,
            ] {
                #expect(text.contains(piece), "\(piece) is not in \(text)")
            }
            // Again, and through a plain load and save: the same bytes.
            try ExperimentStore.save(try ExperimentStore.load(name: "study"))
            #expect(try Data(contentsOf: url) == first)
        }
    }

    @Test func aReplacedOrChangedSelectionInheritsNothing() throws {
        let read = try JSONDecoder().decode(
            ExperimentManifest.SelectionProvenance.self, from: Data(Self.block.utf8))
        #expect(read.carried.fields["devAnswers"] != nil)
        var cell = read
        cell.winningCell.alpha = 0.4
        #expect(cell.carried == CarriedSelection())
        var run = read
        run.sweepRun = "another"
        #expect(run.carried == CarriedSelection())
        let built = ExperimentManifest.SelectionProvenance(
            sweepRun: read.sweepRun, criterion: read.criterion,
            devPromptsHash: read.devPromptsHash, winningCell: read.winningCell,
            metrics: read.metrics)
        #expect(built != read)
        let written = String(decoding: try JSONEncoder().encode(built), as: UTF8.self)
        #expect(!written.contains("devAnswers") && !written.contains("judgmentRun"))
    }

    /// The run stamp (`manifestHash`) covers what it always did, so a run made
    /// before the rest was carried is still a run of its study; a Mac freeze
    /// covers the rest, so a changed marker is a change.
    @Test func theRunStampIsUnchangedAndAMacFreezeCoversTheRest() throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "carried-selection") { _ in
            _ = try write(
                Self.block.replacingOccurrences(of: #""yes": true"#, with: #""yes": {"rows": 2}"#))
            var manifest = try ExperimentStore.load(name: "study")
            var dropped = manifest
            dropped.conditions[0].selection?.carried = CarriedSelection()
            #expect(ExperimentStore.manifestHash(manifest) == ExperimentStore.manifestHash(dropped))
            #expect(ExperimentStore.freezeContentHash(dropped) == ExperimentStore.manifestHash(dropped))
            #expect(ExperimentStore.freezeContentHash(manifest) != ExperimentStore.manifestHash(manifest))

            manifest.status = .frozen
            manifest.frozenBy = "swift"
            manifest.freezeHash = ExperimentStore.freezeContentHash(manifest)
            let changed = "manifest content changed after freeze (hash mismatch)"
            #expect(!ExperimentStore.verify(manifest).contains(changed))
            var marker = manifest
            marker.conditions[0].selection?.carried.fields["yes"] = .object(["rows": .integer(1)])
            #expect(ExperimentStore.verify(marker).contains(changed))
            var removed = manifest
            removed.conditions[0].selection?.carried = CarriedSelection()
            #expect(ExperimentStore.verify(removed).contains(changed))
            // Evidence that appears after a freeze that never covered it.
            var added = manifest
            added.freezeHash = ExperimentStore.manifestHash(manifest)
            #expect(ExperimentStore.verify(added).contains(changed))
        }
    }
}
