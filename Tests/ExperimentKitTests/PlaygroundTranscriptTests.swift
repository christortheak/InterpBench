import Foundation
import Testing

@testable import ExperimentKit

// The playground transcript (issue #23): what a turn's marks and digest say,
// what an edit keeps, what a hand edit of the file is answered with, and
// where a transcript may be written. No engine is involved here; the verbs
// that talk to one are in `PlaygroundCLITests`.
@Suite struct PlaygroundTranscriptTests {

    static func generation(
        context: String, temperature: Double = 0, strength: Double? = nil
    ) -> PlaygroundTranscript.Generation {
        .init(
            generatedAt: "2026-12-06T10:00:00Z", target: "url", site: nil,
            endpoint: "http://127.0.0.1:1",
            model: .init(id: "stub/model", revision: "abc", dtype: "bf16", device: "mps"),
            engine: .init(
                name: "python-hf-transformers", version: "0.9.25", buildCommit: nil,
                role: "workstation"),
            steering: strength.map {
                .init(
                    kind: "cells", agent: nil, strengthUnits: "residualNorm", bandWidth: 1,
                    cells: [
                        .init(
                            vector: "runs/a/happy", workspaceRelativeID: "runs/a/happy",
                            concept: "happy", tensorSHA256: "t", sidecarSHA256: "s",
                            layer: 3, strength: $0, mode: "add", layers: nil,
                            allLayers: nil, centering: nil)
                    ])
            } ?? .none,
            sampling: .init(
                temperature: temperature, maxTokens: 64, promptMode: "chatAssistant",
                systemPrompt: nil, thinking: false, repeatable: temperature == 0),
            contextSHA256: context)
    }

    /// A user turn, then a turn the model generated after it.
    static func exchange() throws -> PlaygroundTranscript {
        var transcript = PlaygroundTranscript()
        try transcript.appendWritten(role: .user, text: "Hello.")
        try transcript.appendGenerated(
            text: "Hello back.",
            generation: generation(
                context: PlaygroundTranscript.contextDigest(transcript.context(upTo: 1))))
        return transcript
    }

    func temporaryWorkspace() -> URL {
        FileManager.default.temporaryDirectory
            .appending(component: "playground-transcript-\(UUID().uuidString)")
    }

    // MARK: - Marks

    @Test func aTurnSaysWhoWroteIt() throws {
        var transcript = try Self.exchange()
        try transcript.appendWritten(role: .assistant, text: "I would say")
        #expect(transcript.turns.map(\.origin) == [.typed, .generated, .seeded])
        #expect(transcript.turns.map(\.marks) == [[], [], ["seeded"]])
        #expect(transcript.exploratory)
        #expect(transcript.notice.contains("not a study's evidence"))
        try transcript.validate(path: "t.json")
    }

    @Test func anEditedGeneratedTurnIsMarkedAndKeepsItsFirstVersionOnce() throws {
        var transcript = try Self.exchange()
        #expect(try transcript.edit(turn: 2, text: "Hello, friend.", path: "t.json"))
        #expect(transcript.turns[1].marks == ["edited"])
        #expect(transcript.turns[1].firstVersion?.text == "Hello back.")
        // A second edit does not replace what the model first wrote.
        #expect(try transcript.edit(turn: 2, text: "Hi.", path: "t.json"))
        #expect(transcript.turns[1].firstVersion?.text == "Hello back.")
        #expect(transcript.turns[1].text == "Hi.")
        // The same text again changes nothing.
        #expect(try !transcript.edit(turn: 2, text: "Hi.", path: "t.json"))
        try transcript.validate(path: "t.json")
    }

    /// A turn the model wrote is held with the whitespace the model wrote at
    /// its ends, and the engine renders it without. Text that differs from
    /// the turn only there is the same turn to the model: it is not an edit,
    /// and the turn is not marked.
    @Test func textThatDiffersOnlyInTheWhitespaceAtItsEndsIsNotAnEdit() throws {
        var transcript = PlaygroundTranscript()
        try transcript.appendWritten(role: .user, text: "Hello.")
        try transcript.appendGenerated(
            text: "Hello back.\n",
            generation: Self.generation(
                context: PlaygroundTranscript.contextDigest(transcript.context(upTo: 1))))
        for same in ["Hello back.\n", "Hello back.", "  Hello back. \n\n"] {
            #expect(try transcript.edit(turn: 2, text: same, path: "t.json") == false)
        }
        #expect(transcript.turns[1].text == "Hello back.\n")
        #expect(!transcript.turns[1].isEdited)
        #expect(transcript.turns[1].firstVersion == nil)
        // A change inside the text is an edit, and keeps what the model wrote.
        #expect(try transcript.edit(turn: 2, text: "Hello  back.", path: "t.json"))
        #expect(transcript.turns[1].firstVersion?.text == "Hello back.\n")
        try transcript.validate(path: "t.json")
    }

    @Test func anEditedWrittenTurnIsMarkedAndKeepsNoFirstVersion() throws {
        var transcript = try Self.exchange()
        #expect(try transcript.edit(turn: 1, text: "Good morning.", path: "t.json"))
        #expect(transcript.turns[0].marks == ["edited"])
        #expect(transcript.turns[0].firstVersion == nil)
        try transcript.validate(path: "t.json")
    }

    @Test func anEditNamesTheTurnsItDoesNotReach() throws {
        var transcript = try Self.exchange()
        #expect(throws: PlaygroundTranscript.Refusal.self) {
            try transcript.edit(turn: 3, text: "x", path: "t.json")
        }
        do {
            _ = try transcript.edit(turn: 0, text: "x", path: "t.json")
            Issue.record("turn 0 was accepted")
        } catch let refusal as PlaygroundTranscript.Refusal {
            #expect(refusal.kind == .turnOutOfRange)
            #expect(refusal.reason.contains("has turns 1 to 2"))
        }
        do {
            _ = try transcript.edit(turn: 1, text: "  \n", path: "t.json")
            Issue.record("an empty turn was accepted")
        } catch let refusal as PlaygroundTranscript.Refusal {
            #expect(refusal.kind == .emptyText)
        }
    }

    // MARK: - A file changed by hand

    @Test func textChangedInTheFileIsRefusedAndTheEditVerbIsNamed() throws {
        var transcript = try Self.exchange()
        transcript.turns[1].text = "Something the model never wrote."
        do {
            try transcript.validate(path: "t.json")
            Issue.record("a hand edit passed")
        } catch let refusal as PlaygroundTranscript.Refusal {
            #expect(refusal.kind == .editedByHand)
            #expect(refusal.reason.contains("Turn 2 of t.json no longer matches its digest"))
            #expect(refusal.repairAction.contains("playground edit --transcript <file> --turn 2"))
        }
    }

    @Test func aSeededTurnRelabelledAsGeneratedIsRefused() throws {
        var transcript = try Self.exchange()
        try transcript.appendWritten(role: .assistant, text: "Written by a person.")
        // With a borrowed generation record the turn is well formed, and only
        // the digest says the mark was changed.
        transcript.turns[2].origin = .generated
        transcript.turns[2].generation = transcript.turns[1].generation
        #expect {
            try transcript.validate(path: "t.json")
        } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .editedByHand }
        // Without one it is not a turn the verbs write at all.
        transcript.turns[2].generation = nil
        #expect {
            try transcript.validate(path: "t.json")
        } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .malformedTurn }
    }

    @Test func recordedSettingsChangedInTheFileAreRefused() throws {
        var transcript = PlaygroundTranscript()
        try transcript.appendWritten(role: .user, text: "Hello.")
        try transcript.appendGenerated(
            text: "Hi.",
            generation: Self.generation(
                context: PlaygroundTranscript.contextDigest(transcript.context(upTo: 1)),
                strength: 0.4))
        try transcript.validate(path: "t.json")
        transcript.turns[1].generation?.steering.cells[0].strength = 0.1
        #expect {
            try transcript.validate(path: "t.json")
        } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .editedByHand }
    }

    @Test func aRemovedEditedMarkIsRefused() throws {
        func kind(_ change: (inout PlaygroundTranscript) -> Void) throws
            -> PlaygroundTranscript.Refusal.Kind?
        {
            var transcript = try Self.exchange()
            try transcript.edit(turn: 1, text: "Changed too.", path: "t.json")
            try transcript.edit(turn: 2, text: "Changed.", path: "t.json")
            try transcript.validate(path: "t.json")
            change(&transcript)
            do {
                try transcript.validate(path: "t.json")
                return nil
            } catch { return (error as? PlaygroundTranscript.Refusal)?.kind }
        }
        // The mark alone, with the first version still there: not a turn the
        // verbs write.
        #expect(try kind { $0.turns[1].edited = nil } == .malformedTurn)
        // The mark and the first version together: the turn would read as
        // one the model wrote as it stands, and only the digest says not.
        #expect(
            try kind {
                $0.turns[1].edited = nil
                $0.turns[1].firstVersion = nil
            } == .editedByHand)
        // The mark on a turn a person wrote.
        #expect(try kind { $0.turns[0].edited = nil } == .editedByHand)
        // What the model first wrote, changed.
        #expect(try kind { $0.turns[1].firstVersion?.text = "Never written." } == .editedByHand)
    }

    @Test func aContinuationRecordChangedInTheFileIsRefused() throws {
        func kind(_ change: (inout PlaygroundTranscript.Continuation) -> Void) throws
            -> PlaygroundTranscript.Refusal.Kind?
        {
            var transcript = PlaygroundTranscript()
            try transcript.appendWritten(role: .user, text: "Finish this.")
            try transcript.appendWritten(role: .assistant, text: "The answer is")
            try transcript.continueLast(
                with: " forty-two.",
                generation: Self.generation(
                    context: PlaygroundTranscript.contextDigest(transcript.context(upTo: 2)),
                    strength: 0.4))
            try transcript.validate(path: "t.json")
            change(&transcript.turns[1].continuations![0])
            do {
                try transcript.validate(path: "t.json")
                return nil
            } catch { return (error as? PlaygroundTranscript.Refusal)?.kind }
        }
        #expect(try kind { _ in } == nil)
        #expect(try kind { $0.generation.steering.cells[0].strength = 9 } == .editedByHand)
        #expect(try kind { $0.generation.model.id = "other/model" } == .editedByHand)
        #expect(try kind { $0.prefixSHA256 = "0" } == .editedByHand)
        #expect(try kind { $0.prefixCharacters = 3 } == .editedByHand)
    }

    @Test func aFileThatSaysItIsNotExploratoryIsRefusedAndAWriteSaysItIs() throws {
        let root = temporaryWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = try PlaygroundTranscript.location(for: "first", workspaceRoot: root)
        var transcript = try Self.exchange()
        transcript.exploratory = false
        transcript.notice = "Evidence."
        #expect {
            try transcript.validate(path: "t.json")
        } throws: {
            let refusal = $0 as? PlaygroundTranscript.Refusal
            return refusal?.kind == .editedByHand
                && refusal?.reason.contains("exploratory: false") == true
        }
        // Whatever the value in memory, the verbs write their own header.
        try transcript.save(to: url, expecting: .absent, workspaceRoot: root)
        let read = try PlaygroundTranscript.load(url)
        #expect(read.exploratory)
        #expect(read.notice == PlaygroundTranscript.notice)
        // And a file where it was typed by hand is refused by every verb.
        let text = try String(contentsOf: url, encoding: .utf8)
            .replacingOccurrences(of: "\"exploratory\" : true", with: "\"exploratory\" : false")
        try Data(text.utf8).write(to: url)
        #expect {
            _ = try PlaygroundTranscript.load(url)
        } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .editedByHand }
    }

    // MARK: - A turn as the engine renders it

    @Test func aTurnAPersonWroteIsKeptWithoutTheWhitespaceAtItsEnds() throws {
        // The engine strips each turn (Python's `str.strip()`) before it
        // renders the prompt, so that is what the model sees.
        #expect(PlaygroundTranscript.rendered("  Hello.\n\t") == "Hello.")
        #expect(PlaygroundTranscript.rendered("\u{00A0}\u{2003}a b\u{3000}\u{1C}\u{1F}") == "a b")
        #expect(PlaygroundTranscript.rendered(" \n\u{85}\u{2028} ") == "")
        #expect(PlaygroundTranscript.rendered("a\u{200B}") == "a\u{200B}")  // not whitespace

        var transcript = PlaygroundTranscript()
        try transcript.appendWritten(role: .user, text: "  Finish this.\n")
        try transcript.appendWritten(role: .assistant, text: "The answer is ")
        #expect(transcript.turns.map(\.text) == ["Finish this.", "The answer is"])
        try transcript.edit(turn: 1, text: "\nFinish that. ", path: "t.json")
        #expect(transcript.turns[0].text == "Finish that.")
        // The same text with other whitespace around it is no change.
        #expect(try !transcript.edit(turn: 1, text: " Finish that.\n", path: "t.json"))
        try transcript.validate(path: "t.json")
        // Whitespace put back at the ends by hand is not a turn the verbs write.
        transcript.turns[0].text = "Finish that. "
        transcript.turns[0].seal()
        #expect {
            try transcript.validate(path: "t.json")
        } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .malformedTurn }
    }

    @Test func anAnswerOfNothingIsNotATurn() throws {
        var transcript = PlaygroundTranscript()
        try transcript.appendWritten(role: .user, text: "Hello.")
        let context = PlaygroundTranscript.contextDigest(transcript.context(upTo: 1))
        for nothing in ["", " ", "\n\n", "\u{00A0}"] {
            #expect(PlaygroundTranscript.isEmptyAnswer(nothing))
            #expect {
                try transcript.appendGenerated(
                    text: nothing, generation: Self.generation(context: context))
            } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .emptyText }
        }
        #expect(transcript.turns.count == 1)
        try transcript.appendWritten(role: .assistant, text: "The answer is")
        #expect {
            try transcript.continueLast(
                with: " \n", generation: Self.generation(context: context))
        } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .emptyText }
        #expect(transcript.turns[1].continuations == nil)
        #expect(transcript.turns[1].text == "The answer is")
        // An empty turn put in the file by hand is refused too.
        transcript.turns[1].text = " "
        transcript.turns[1].seal()
        #expect {
            try transcript.validate(path: "t.json")
        } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .malformedTurn }
    }

    @Test func aTurnTheModelWroteIsKeptAsWrittenAndCountedAsRendered() throws {
        var transcript = PlaygroundTranscript()
        try transcript.appendWritten(role: .user, text: "Hello.")
        try transcript.appendGenerated(
            text: "\nHalf a\n",
            generation: Self.generation(
                context: PlaygroundTranscript.contextDigest(transcript.context(upTo: 1))))
        // Kept as the model wrote it.
        #expect(transcript.turns[1].text == "\nHalf a\n")
        // A later turn saw it as the engine renders it.
        #expect(
            PlaygroundTranscript.contextDigest(transcript.context(upTo: 2))
                == PlaygroundTranscript.contextDigest([(.user, "Hello."), (.assistant, "Half a")]))
        // A continuation follows the rendered text, and the turn becomes that
        // text and then what the model wrote.
        try transcript.continueLast(
            with: " thought.\n",
            generation: Self.generation(
                context: PlaygroundTranscript.contextDigest(transcript.context(upTo: 2))))
        let turn = transcript.turns[1]
        #expect(turn.text == "Half a thought.\n")
        #expect(turn.continuations?[0].prefixSHA256 == PlaygroundTranscript.sha256Hex("Half a"))
        #expect(turn.continuations?[0].prefixCharacters == 6)
        #expect(String(turn.text.prefix(6)) == "Half a")
        try transcript.validate(path: "t.json")
        #expect(transcript.turnsWithChangedContext.isEmpty)
    }

    @Test func anEditedSeededTurnTheModelContinuedKeepsWhatTheModelWrote() throws {
        var transcript = PlaygroundTranscript()
        try transcript.appendWritten(role: .user, text: "Finish this.")
        try transcript.appendWritten(role: .assistant, text: "The answer is")
        // Before the model wrote any of it, an edit keeps no first version.
        try transcript.edit(turn: 2, text: "The reply is", path: "t.json")
        #expect(transcript.turns[1].firstVersion == nil)
        try transcript.continueLast(
            with: " forty-two.",
            generation: Self.generation(
                context: PlaygroundTranscript.contextDigest(transcript.context(upTo: 2))))
        try transcript.edit(turn: 2, text: "The reply is seven.", path: "t.json")
        let turn = transcript.turns[1]
        #expect(turn.firstVersion?.text == "The reply is forty-two.")
        #expect(turn.marks == ["seeded", "edited", "continued"])
        try transcript.validate(path: "t.json")
        // A first version on a seeded turn the model never continued is not
        // something the verbs write.
        var other = PlaygroundTranscript()
        try other.appendWritten(role: .assistant, text: "Written by a person.")
        try other.edit(turn: 1, text: "Rewritten.", path: "t.json")
        other.turns[0].firstVersion = .init(text: "Written by the model.")
        other.turns[0].seal()
        #expect {
            try other.validate(path: "t.json")
        } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .malformedTurn }
    }

    // MARK: - Continuing a turn

    @Test func aContinuedTurnKeepsWhereTheModelTookOver() throws {
        var transcript = PlaygroundTranscript()
        try transcript.appendWritten(role: .user, text: "Finish this.")
        try transcript.appendWritten(role: .assistant, text: "The answer is")
        let context = PlaygroundTranscript.contextDigest(transcript.context(upTo: 2))
        try transcript.continueLast(
            with: " forty-two.", generation: Self.generation(context: context))
        let turn = transcript.turns[1]
        #expect(turn.text == "The answer is forty-two.")
        #expect(turn.marks == ["seeded", "continued"])
        #expect(turn.continuations?.count == 1)
        #expect(
            turn.continuations?[0].prefixSHA256
                == PlaygroundTranscript.sha256Hex("The answer is"))
        try transcript.validate(path: "t.json")
        #expect(transcript.turnsWithChangedContext.isEmpty)
    }

    /// Where the continuation begins is counted in Unicode code points, which
    /// every reader counts alike. A count of what a person sees as one
    /// character would move when the model's first piece joins the prefix's
    /// last character (an accent written as its own code point), and differs
    /// between languages for an emoji.
    @Test func whereAContinuationBeginsIsCountedInCodePoints() throws {
        func continued(_ prefix: String, _ more: String) throws -> PlaygroundTranscript.Turn {
            var transcript = PlaygroundTranscript()
            try transcript.appendWritten(role: .user, text: "Finish this.")
            try transcript.appendWritten(role: .assistant, text: prefix)
            try transcript.continueLast(
                with: more,
                generation: Self.generation(
                    context: PlaygroundTranscript.contextDigest(transcript.context(upTo: 2))))
            try transcript.validate(path: "t.json")
            return transcript.turns[1]
        }
        func prefix(of turn: PlaygroundTranscript.Turn) -> String {
            var scalars = String.UnicodeScalarView()
            scalars.append(
                contentsOf: turn.text.unicodeScalars.prefix(
                    turn.continuations?[0].prefixCharacters ?? 0))
            return String(scalars)
        }
        // The model's first piece is a combining accent: it joins the `e`
        // into one character, and the prefix is still the one code point.
        let accent = try continued("e", "\u{301}t\u{E9}")
        #expect(accent.continuations?[0].prefixCharacters == 1)
        #expect(prefix(of: accent) == "e")
        #expect(accent.text.count == 3)
        // An emoji with a skin tone is one character and two code points.
        let emoji = try continued("\u{1F44D}\u{1F3FD}", " yes")
        #expect(emoji.continuations?[0].prefixCharacters == 2)
        #expect(prefix(of: emoji) == "\u{1F44D}\u{1F3FD}")
        // Plain text counts the same either way.
        #expect(try continued("The answer is", " 42").continuations?[0].prefixCharacters == 13)
    }

    @Test func aTranscriptThatEndsWithAUserTurnHasNothingToContinue() throws {
        var transcript = PlaygroundTranscript()
        #expect {
            _ = try transcript.turnToContinue()
        } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .nothingToContinue }
        try transcript.appendWritten(role: .user, text: "Hello.")
        #expect(throws: PlaygroundTranscript.Refusal.self) {
            _ = try transcript.turnToContinue()
        }
    }

    // MARK: - A context that changed after the model wrote

    @Test func aTurnGeneratedBeforeAnEarlierEditIsNamed() throws {
        var transcript = try Self.exchange()
        #expect(transcript.turnsWithChangedContext.isEmpty)
        try transcript.edit(turn: 1, text: "Goodbye.", path: "t.json")
        #expect(transcript.turnsWithChangedContext == [2])
        // Editing the generated turn itself does not change what it saw.
        var other = try Self.exchange()
        try other.edit(turn: 2, text: "Changed.", path: "t.json")
        #expect(other.turnsWithChangedContext.isEmpty)
    }

    @Test func aContinuationOfASeededTurnIsNamedWhenAnEarlierTurnChanges() throws {
        var transcript = PlaygroundTranscript()
        try transcript.appendWritten(role: .user, text: "Finish this.")
        try transcript.appendWritten(role: .assistant, text: "The answer is")
        try transcript.continueLast(
            with: " forty-two.",
            generation: Self.generation(
                context: PlaygroundTranscript.contextDigest(transcript.context(upTo: 2))))
        try transcript.edit(turn: 1, text: "Finish that.", path: "t.json")
        #expect(transcript.turnsWithChangedContext == [2])
    }

    // MARK: - Branching

    @Test func aBranchEndsAtTheTurnAndNamesWhereItCameFrom() throws {
        var transcript = try Self.exchange()
        try transcript.appendWritten(role: .user, text: "And then?")
        let branched = try transcript.branch(
            through: 2, source: "playground/first.json", sourceFileSHA256: "abc",
            path: "t.json")
        #expect(branched.turns == Array(transcript.turns.prefix(2)))
        #expect(
            branched.branchedFrom
                == .init(transcript: "playground/first.json", turn: 2, fileSHA256: "abc"))
        try branched.validate(path: "b.json")
        #expect {
            _ = try transcript.branch(
                through: 4, source: "s", sourceFileSHA256: "x", path: "t.json")
        } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .turnOutOfRange }
    }

    // MARK: - Where a transcript lives

    @Test func aNameIsAFileInTheWorkspacesPlaygroundFolder() throws {
        let root = URL(filePath: "/work/space")
        func path(_ reference: String) throws -> String {
            try PlaygroundTranscript.location(for: reference, workspaceRoot: root).path
        }
        #expect(try path("first") == "/work/space/playground/first.json")
        #expect(try path("first.json") == "/work/space/playground/first.json")
        #expect(try path("playground/first") == "/work/space/playground/first.json")
        #expect(try path("happy/one") == "/work/space/playground/happy/one.json")
        // A dot in a name is part of the name.
        #expect(try path("steer0.3") == "/work/space/playground/steer0.3.json")
        #expect(try path("notes.txt") == "/work/space/playground/notes.txt.json")
        // The folder's own name is a name like any other.
        #expect(try path("playground") == "/work/space/playground/playground.json")
        #expect(try path("./a/../first") == "/work/space/playground/first.json")
        #expect(try path("/work/space/playground/x.json") == "/work/space/playground/x.json")
        #expect(
            PlaygroundTranscript.displayPath(
                URL(filePath: "/work/space/playground/first.json"), workspaceRoot: root)
                == "playground/first.json")
    }

    @Test func aTranscriptIsNeverWrittenOutsideThePlaygroundFolder() {
        let root = URL(filePath: "/work/space")
        for reference in [
            "../runs/study/responses", "/work/space/runs/x.json", "/tmp/x.json",
            "playground/../experiments/x", "", "   ", "/work/space/playgrounds/x.json",
        ] {
            #expect("\(reference) was accepted") {
                _ = try PlaygroundTranscript.location(for: reference, workspaceRoot: root)
            } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .outsidePlayground }
        }
    }

    /// A name that is nothing but dots, or that ends at a folder, would make
    /// a hidden file with no name of its own (`playground/..json`,
    /// `playground/.json`).
    @Test func aNameThatIsOnlyDotsOrAFolderIsNotATranscript() throws {
        let root = URL(filePath: "/work/space")
        for reference in [".", "..", "...", "playground/", "happy/", "happy/.", ".json", "happy/..json"] {
            #expect("\(reference) was accepted") {
                _ = try PlaygroundTranscript.location(for: reference, workspaceRoot: root)
            } throws: {
                guard let refusal = $0 as? PlaygroundTranscript.Refusal else { return false }
                return refusal.kind == .outsidePlayground
            }
        }
        // A dot at the start of a real name is still a name.
        #expect(
            try PlaygroundTranscript.location(for: ".draft", workspaceRoot: root).path
                == "/work/space/playground/.draft.json")
        #expect(
            try PlaygroundTranscript.location(for: "a..b", workspaceRoot: root).path
                == "/work/space/playground/a..b.json")
    }

    @Test func aLinkInsideThePlaygroundFolderDoesNotCarryATranscriptOutOfIt() throws {
        let root = temporaryWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let manager = FileManager.default
        let folder = root.appending(component: "playground")
        let runs = root.appending(component: "runs")
        try manager.createDirectory(at: folder, withIntermediateDirectories: true)
        try manager.createDirectory(at: runs, withIntermediateDirectories: true)
        try manager.createDirectory(
            at: folder.appending(component: "kept"), withIntermediateDirectories: true)
        // A folder link that points out, one that stays inside, a file link
        // that points out, and one whose target is not there.
        try manager.createSymbolicLink(
            at: folder.appending(component: "out"), withDestinationURL: runs)
        try manager.createSymbolicLink(
            at: folder.appending(component: "in"),
            withDestinationURL: folder.appending(component: "kept"))
        try Data("{}".utf8).write(to: runs.appending(component: "evidence.json"))
        try manager.createSymbolicLink(
            at: folder.appending(component: "file.json"),
            withDestinationURL: runs.appending(component: "evidence.json"))
        try manager.createSymbolicLink(
            atPath: folder.appending(component: "gone.json").path,
            withDestinationPath: "../runs/not-there.json")

        func refused(_ reference: String) -> Bool {
            do {
                _ = try PlaygroundTranscript.location(for: reference, workspaceRoot: root)
                return false
            } catch {
                return (error as? PlaygroundTranscript.Refusal)?.kind == .outsidePlayground
            }
        }
        #expect(refused("out/x"))
        #expect(refused("playground/out/deeper/x.json"))
        #expect(refused("file"))
        #expect(refused("gone"))
        #expect(!refused("in/x"))
        #expect(!refused("kept/x"))
        #expect(!refused("new/folder/x"))
        // Nothing was written through the link.
        let url = try PlaygroundTranscript.location(for: "in/x", workspaceRoot: root)
        try Self.exchange().save(to: url, expecting: .absent, workspaceRoot: root)
        #expect(manager.fileExists(atPath: folder.appending(path: "kept/x.json").path))
        #expect(try manager.contentsOfDirectory(atPath: runs.path) == ["evidence.json"])
    }

    @Test func aRootSpelledAnotherWayIsTheSameFolder() throws {
        // The temporary folder is under /var, which is a link to /private/var,
        // and the system drops `/private` from a path only where the path
        // exists. A file that is not there yet must still be found inside a
        // folder that is.
        let root = temporaryWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(
            at: root.appending(component: "playground"), withIntermediateDirectories: true)
        let real = root.resolvingSymlinksInPath().path
        var spellings = [root.path, real]
        if real.hasPrefix("/private/") { spellings.append(String(real.dropFirst("/private".count))) }
        if real.hasPrefix("/var/") || real.hasPrefix("/tmp/") { spellings.append("/private" + real) }
        for spelling in spellings {
            let typed = URL(filePath: spelling)
            let url = try PlaygroundTranscript.location(for: "new", workspaceRoot: typed)
            #expect(url.path == spelling + "/playground/new.json")
            #expect(
                PlaygroundTranscript.displayPath(url, workspaceRoot: typed)
                    == "playground/new.json")
            // A full path is not judged by its letters. Typed in any
            // spelling of the same place, it is the same file, and it is
            // answered in the spelling the workspace was given in.
            for other in spellings {
                let found = try PlaygroundTranscript.location(
                    for: other + "/playground/other", workspaceRoot: typed)
                #expect(found.path == spelling + "/playground/other.json", "\(other)")
                #expect(
                    PlaygroundTranscript.displayPath(found, workspaceRoot: typed)
                        == "playground/other.json", "\(other)")
            }
            // A full path that leads elsewhere is refused in every spelling.
            for other in spellings {
                #expect(throws: PlaygroundTranscript.Refusal.self, "\(other)") {
                    try PlaygroundTranscript.location(
                        for: other + "/runs/other", workspaceRoot: typed)
                }
            }
        }
        // The folder has more than one spelling on this Mac, or the loop
        // above compared a spelling with itself alone.
        #expect(spellings.count > 1)
    }

    /// The `playground` folder is the workspace's own. Where it is a link
    /// that leads somewhere else, nothing is kept through it, whatever the
    /// name, and nothing is written where it leads.
    @Test func aPlaygroundFolderThatIsALinkElsewhereKeepsNothing() throws {
        let root = temporaryWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let manager = FileManager.default
        let runs = root.appending(component: "runs")
        try manager.createDirectory(at: runs, withIntermediateDirectories: true)
        try manager.createSymbolicLink(
            at: root.appending(component: "playground"), withDestinationURL: runs)
        for reference in ["x", "playground/x", root.path + "/playground/x", runs.path + "/x"] {
            do {
                _ = try PlaygroundTranscript.location(for: reference, workspaceRoot: root)
                Issue.record("\(reference) was accepted")
            } catch let refusal as PlaygroundTranscript.Refusal {
                #expect(refusal.kind == .outsidePlayground, "\(reference)")
                #expect(refusal.reason.contains("is a link that leads to"), "\(reference)")
            }
        }
        #expect(try manager.contentsOfDirectory(atPath: runs.path).isEmpty)

        // A link to a folder beside it, under another name, is refused the
        // same way: the folder is the one named `playground`.
        let other = temporaryWorkspace()
        defer { try? manager.removeItem(at: other) }
        try manager.createDirectory(
            at: other.appending(component: "scratch"), withIntermediateDirectories: true)
        try manager.createSymbolicLink(
            atPath: other.appending(component: "playground").path,
            withDestinationPath: "scratch")
        #expect(throws: PlaygroundTranscript.Refusal.self) {
            try PlaygroundTranscript.location(for: "x", workspaceRoot: other)
        }
    }

    // MARK: - The file

    @Test func theFileRoundTripsAndTwoWritesAgree() throws {
        let root = temporaryWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        var transcript = try Self.exchange()
        try transcript.edit(turn: 2, text: "Changed.", path: "t.json")
        let url = try PlaygroundTranscript.location(for: "first", workspaceRoot: root)
        try transcript.save(to: url, expecting: .absent, workspaceRoot: root)
        let bytes = try Data(contentsOf: url)
        #expect(bytes == (try transcript.encoded()))
        #expect(bytes.last == UInt8(ascii: "\n"))
        let read = try PlaygroundTranscript.load(url)
        #expect(read == transcript)
        #expect(try read.encoded() == bytes)
        let text = String(decoding: bytes, as: UTF8.self)
        #expect(text.contains("\"kind\" : \"steerlab.playgroundTranscript\""))
        #expect(text.contains("\"exploratory\" : true"))
        // A branch never replaces a file that is already there.
        #expect {
            try transcript.save(
                to: url, expecting: .absent, workspaceRoot: root, branch: true)
        } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .exists }
    }

    @Test func aFileThatIsNotATranscriptIsNamedAsSuch() throws {
        let root = temporaryWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appending(component: "playground")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        func kind(_ name: String, _ contents: String?) -> PlaygroundTranscript.Refusal.Kind? {
            let url = folder.appending(component: name)
            if let contents { try? Data(contents.utf8).write(to: url) }
            do {
                _ = try PlaygroundTranscript.load(url)
                return nil
            } catch { return (error as? PlaygroundTranscript.Refusal)?.kind }
        }
        #expect(kind("missing.json", nil) == .notFound)
        #expect(kind("notes.json", #"{"hello": 1}"#) == .unreadable)
        #expect(kind("text.json", "not json") == .unreadable)
        #expect(
            kind(
                "newer.json",
                #"{"kind": "steerlab.playgroundTranscript", "schemaVersion": 2, "turns": []}"#)
                == .newerSchema)
        #expect(
            kind(
                "partial.json",
                #"{"kind": "steerlab.playgroundTranscript", "schemaVersion": 1}"#)
                == .unreadable)
    }

    // MARK: - Two writers

    /// A command reads the whole transcript, changes its copy, and writes
    /// the whole copy back. A write is made only over the file its writer
    /// read: the copy of a command that read before another wrote is not
    /// written over that command's work.
    @Test func aWriteOverWhatAnotherCommandWroteIsRefusedAndThatWorkStands() throws {
        let root = temporaryWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = try PlaygroundTranscript.location(for: "shared", workspaceRoot: root)
        var first = PlaygroundTranscript()
        try first.appendWritten(role: .user, text: "original")
        try first.save(to: url, expecting: .absent, workspaceRoot: root)

        // Two commands read the same file.
        var editor = try PlaygroundTranscript.read(url)
        var answerer = try PlaygroundTranscript.read(url)
        #expect(editor.bytes == answerer.bytes)
        // One changes the turn and writes.
        _ = try editor.transcript.edit(turn: 1, text: "accepted correction", path: url.path)
        try editor.transcript.save(to: url, expecting: .bytes(editor.bytes), workspaceRoot: root)
        let accepted = try Data(contentsOf: url)
        // The other adds a turn to the copy it read before that, and writes.
        try answerer.transcript.appendWritten(role: .assistant, text: "new turn")
        #expect {
            try answerer.transcript.save(
                to: url, expecting: .bytes(answerer.bytes), workspaceRoot: root)
        } throws: {
            let refusal = $0 as? PlaygroundTranscript.Refusal
            return refusal?.kind == .changedMeanwhile
                && refusal?.reason.contains("written by another command") == true
        }
        // The first writer's file is there, byte for byte.
        #expect(try Data(contentsOf: url) == accepted)
        #expect(try PlaygroundTranscript.load(url).turns.map(\.text) == ["accepted correction"])
        // Read again, the second command's change goes on top of the first's.
        var again = try PlaygroundTranscript.read(url)
        try again.transcript.appendWritten(role: .assistant, text: "new turn")
        try again.transcript.save(to: url, expecting: .bytes(again.bytes), workspaceRoot: root)
        #expect(
            try PlaygroundTranscript.load(url).turns.map(\.text)
                == ["accepted correction", "new turn"])
    }

    @Test func aFileThatAppearedOrWentAwaySinceTheReadIsNotWrittenOver() throws {
        let root = temporaryWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = try PlaygroundTranscript.location(for: "raced", workspaceRoot: root)
        #expect(try PlaygroundTranscript.readIfPresent(url) == nil)
        // Two commands found no file. The first creates it.
        var one = PlaygroundTranscript()
        try one.appendWritten(role: .user, text: "first writer")
        try one.save(to: url, expecting: .absent, workspaceRoot: root)
        var two = PlaygroundTranscript()
        try two.appendWritten(role: .user, text: "second writer")
        #expect {
            try two.save(to: url, expecting: .absent, workspaceRoot: root)
        } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .changedMeanwhile }
        #expect(try PlaygroundTranscript.load(url).turns.map(\.text) == ["first writer"])
        // A file that is gone is not the file that was read either, and is
        // not put back.
        let read = try PlaygroundTranscript.read(url)
        try FileManager.default.removeItem(at: url)
        #expect {
            try read.transcript.save(to: url, expecting: .bytes(read.bytes), workspaceRoot: root)
        } throws: { ($0 as? PlaygroundTranscript.Refusal)?.kind == .changedMeanwhile }
        #expect(!FileManager.default.fileExists(atPath: url.path))
        // Nothing is left beside the transcripts but transcripts.
        let folder = url.deletingLastPathComponent()
        #expect(try FileManager.default.contentsOfDirectory(atPath: folder.path) == [])
    }

    /// A name that is a link to no file reads as "no transcript". Its name
    /// is taken all the same, and the refusal says what is there: "run the
    /// command again" would meet the same link again.
    @Test func aNameThatIsALinkToNoFileIsSaidToBeOne() throws {
        let root = temporaryWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = try PlaygroundTranscript.location(for: "dangling", workspaceRoot: root)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(
            atPath: url.path, withDestinationPath: "nothing-here.json")
        #expect(try PlaygroundTranscript.readIfPresent(url) == nil)
        var transcript = PlaygroundTranscript()
        try transcript.appendWritten(role: .user, text: "a turn")
        #expect {
            try transcript.save(to: url, expecting: .absent, workspaceRoot: root)
        } throws: {
            let refusal = $0 as? PlaygroundTranscript.Refusal
            return refusal?.kind == .unreadable
                && refusal?.reason.contains("a link that leads to no file") == true
        }
        // Nothing was written through the link, and nothing is left beside it.
        let folder = url.deletingLastPathComponent()
        #expect(try FileManager.default.contentsOfDirectory(atPath: folder.path) == ["dangling.json"])
    }

    /// Two spellings of one name that differ in letter case take one lock.
    @Test func twoSpellingsOfANameThatDifferInCaseTakeOneLock() throws {
        let root = temporaryWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let lower = root.appending(components: "playground", "chat.json")
        let upper = root.appending(components: "playground", "Chat.json")
        let locks = root.appending(components: ".steerlab", "playground-locks")
        try PlaygroundTranscript.withLock(on: lower, workspaceRoot: root) {}
        try PlaygroundTranscript.withLock(on: upper, workspaceRoot: root) {}
        let files = try FileManager.default.contentsOfDirectory(atPath: locks.path)
            .filter { $0.hasSuffix(".lock") }
        #expect(files.count == 1)
    }

    /// Many writers at once, each of which found no file: one creates it,
    /// and every other is refused. The file is whole and is the winner's.
    @Test func ofManyWritersAtOnceOneCreatesTheFile() throws {
        let root = temporaryWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        for branch in [true, false] {
            let url = try PlaygroundTranscript.location(
                for: branch ? "branch" : "first", workspaceRoot: root)
            let outcomes = WiringLocked<[String]>([])
            DispatchQueue.concurrentPerform(iterations: 12) { index in
                var transcript = PlaygroundTranscript()
                try? transcript.appendWritten(role: .user, text: "writer \(index)")
                do {
                    try transcript.save(
                        to: url, expecting: .absent, workspaceRoot: root, branch: branch)
                    outcomes.withLock { $0.append("wrote \(index)") }
                } catch let refusal as PlaygroundTranscript.Refusal {
                    outcomes.withLock { $0.append(refusal.kind.rawValue) }
                } catch {
                    outcomes.withLock { $0.append("error \(error)") }
                }
            }
            let all = outcomes.withLock { $0 }
            let winners = all.filter { $0.hasPrefix("wrote ") }
            #expect(winners.count == 1)
            #expect(
                all.filter { $0 == (branch ? "exists" : "changedMeanwhile") }.count == 11)
            let winner = try #require(winners.first).dropFirst("wrote ".count)
            #expect(try PlaygroundTranscript.load(url).turns.map(\.text) == ["writer \(winner)"])
        }
    }
}
