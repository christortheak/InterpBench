import Foundation
import Testing

@testable import ExperimentKit

/// The installed environment file against the profile's render (public issue
/// #18): one pure comparison, pinned to committed fixtures.
///
/// The fixture is the situation the issue was filed from — a file
/// `bootstrap.sh` wrote from its fallback values at first setup, then edited
/// by hand — compared with the render of the committed example site. Its
/// goldens are the structured block, the text the plan prints, and both
/// advisories, so a change to any word of them is a visible diff.
struct ClusterEnvironmentFileComparisonTests {

    // MARK: Fixtures

    private static var fixtureDirectory: URL {
        URL(filePath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appending(components: "prompts", "fixtures")
    }

    /// Set `STEERLAB_WRITE_ENV_FILE_GOLDENS=1` to rewrite the goldens from
    /// this comparison instead of asserting against them.
    private static var regenerating: Bool {
        ProcessInfo.processInfo.environment["STEERLAB_WRITE_ENV_FILE_GOLDENS"] == "1"
    }

    private func fixture(_ components: String...) throws -> String {
        var url = Self.fixtureDirectory
        for component in components { url = url.appending(component: component) }
        return try String(contentsOf: url, encoding: .utf8)
    }

    private func assertGolden(_ produced: String, _ name: String) throws {
        let url = Self.fixtureDirectory
            .appending(components: "cluster-environment-file", name)
        if Self.regenerating {
            try produced.write(to: url, atomically: true, encoding: .utf8)
            return
        }
        let expected = try String(contentsOf: url, encoding: .utf8)
        #expect(
            produced == expected,
            """
            \(name) drifted from its committed golden. Regenerate with \
            STEERLAB_WRITE_ENV_FILE_GOLDENS=1 only for a deliberate change.
            produced: \(produced)
            """)
    }

    private func sha(_ text: String) -> String {
        ClusterSupportPaths.sha256Hex(Data(text.utf8))
    }

    private func compare(_ installed: String, _ rendered: String)
        -> ClusterEnvironmentFileReport
    {
        ClusterEnvironmentFileComparison.compare(
            installedText: installed, installedSHA256: sha(installed),
            renderedText: rendered, renderSHA256: sha(rendered),
            path: "~/steerlab-cluster.env")
    }

    /// The two values in the hand-kept fixture that sit under secret-like
    /// names. Neither may appear in anything the comparison produces.
    private static let fixtureSecrets = [
        "fixture-literal-token-that-must-never-be-shown",
        "fixture-provider-value-that-must-never-be-shown",
    ]

    private func handKeptReport() throws -> ClusterEnvironmentFileReport {
        compare(
            try fixture("cluster-environment-file", "hand-kept.installed.env.txt"),
            try fixture("cluster-site-profile", "example-slurm-site.env.golden.txt"))
    }

    private func json(_ report: ClusterEnvironmentFileReport) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return String(decoding: try encoder.encode(report), as: UTF8.self) + "\n"
    }

    // MARK: The worked case

    @Test func theHandKeptFileIsComparedVariableByVariable() throws {
        let report = try handKeptReport()
        #expect(report.state == .differs)
        #expect(report.disposition == nil)

        // Only the site sets these. Each names the field that would declare
        // it: a storage role for the lens folder, `extraExports` for the rest.
        #expect(report.onlyOnSite.map(\.name) == [
            "STEERLAB_MAX_LOADED_MODELS", "STEERLAB_LENS_LIBRARY_ROOT",
            "EXAMPLE_PROVIDER_API_KEY",
        ])
        #expect(report.onlyOnSite.map(\.profileField) == [
            "environment.extraExports", "constraints.storageRoots.lensLibrary",
            "environment.extraExports",
        ])
        // A name assigned twice holds its LAST value once the file is sourced.
        #expect(report.onlyOnSite[0].value == "3")
        #expect(report.onlyOnSite[2].masked)
        #expect(report.onlyOnSite[2].value == "<masked>")

        // Both set these, differently. Quoting alone is not a difference
        // (`gpu_p` against `"gpu_p"`, `'gpu:A100:1'` against `"gpu:A100:1"`)
        // unless it changes what the shell does: the node-stage template is
        // double-quoted on the site and single-quoted in the render, so `$`
        // expands in one and not the other.
        #expect(report.changed.map(\.name) == [
            "STEERLAB_SLURM_MEMORY", "STEERLAB_SLURM_GPU_TYPES", "STEERLAB_SLURM_GPU_VRAM",
            "HF_HOME", "STEERLAB_NODE_STAGE_DIR", "STEERLAB_AUTH_TOKEN",
        ])
        let memory = try #require(report.changed.first)
        #expect(memory.siteValue == #""64G""#)
        #expect(memory.profileValue == #""80G""#)
        #expect(memory.profileField == "scheduler.slurm.jobDefaults.memory")
        let token = try #require(report.changed.last)
        #expect(token.masked)
        #expect(token.siteValue == "<masked>" && token.profileValue == "<masked>")
        #expect(token.profileField == "environment.tokenFilePath")

        // Only the render sets these.
        #expect(report.onlyInProfile.first?.name == "STEERLAB_METADATA_REQUIRES_LOCAL_FS")
        #expect(report.onlyInProfile.contains { $0.name == "STEERLAB_MODULES" })
        #expect(!report.onlyInProfile.contains { $0.name == "STEERLAB_SLURM_PARTITION" })

        // `module load`, an assignment without `export`, two assignments on
        // one line, and an export with a trailing comment: four lines that may
        // change what sourcing the file does, counted and not compared.
        #expect(report.uncomparedLineCount == 4)

        try assertGolden(try json(report), "hand-kept.report.golden.json")
        try assertGolden(
            report.differenceLines.joined(separator: "\n") + "\n",
            "hand-kept.difference.golden.txt")
        try assertGolden(
            ClusterEnvironmentFileAdvisory.allCases
                .compactMap { report.advisory(code: $0, siteID: "example-site") }
                .joined(separator: "\n") + "\n",
            "hand-kept.advisories.golden.txt")
    }

    /// The contract's hard line: a value under a secret-like name is in NO
    /// output — not the structured block, not the text, not an advisory, not
    /// the layer summary.
    @Test func noValueUnderASecretLikeNameLeavesTheComparison() throws {
        let report = try handKeptReport()
        var everything = try json(report)
        everything += report.differenceLines.joined(separator: "\n")
        everything += report.summary + report.differingVariablesSentence
        for code in ClusterEnvironmentFileAdvisory.allCases {
            everything += report.advisory(code: code, siteID: "example-site") ?? ""
        }
        for secret in Self.fixtureSecrets {
            #expect(!everything.contains(secret))
        }
        // The names ARE shown: a reader has to know which variable differs.
        #expect(everything.contains("EXAMPLE_PROVIDER_API_KEY"))
        #expect(everything.contains("STEERLAB_AUTH_TOKEN"))

        // Every fragment, in any case, on every side of the comparison.
        for name in [
            "A_TOKEN", "a_secret", "DB_PASSWORD", "db_passwd", "X_CREDENTIAL", "api_key",
        ] {
            let only = compare("export \(name)=hunter2\n", "export OTHER=1\n")
            #expect(only.onlyOnSite.first?.masked == true, "\(name) on the site")
            let ours = compare("export OTHER=1\n", "export \(name)=hunter2\n")
            #expect(ours.onlyInProfile.first?.masked == true, "\(name) in the render")
            let both = compare("export \(name)=hunter2\n", "export \(name)=hunter3\n")
            #expect(both.changed.first?.masked == true, "\(name) changed")
            for report in [only, ours, both] {
                let text = try json(report) + report.differenceLines.joined()
                #expect(!text.contains("hunter"), "\(name) leaked")
            }
        }
        // …and a value under an ordinary name is shown, quotes and all.
        let plain = compare("export HF_HOME=/work/models\n", "export OTHER=1\n")
        #expect(plain.onlyOnSite.first?.value == "/work/models")
        #expect(plain.onlyOnSite.first?.masked == false)
    }

    /// The second fence. A site can keep a token under a name with none of the
    /// six fragments. A value with the shape of a credential is masked
    /// whatever its variable is called — on whichever side it sits, and both
    /// sides of a change if either has it — while its name and field are
    /// still shown. (The shapes are assembled here rather than written out, so
    /// this file holds nothing a secret scanner would stop on.)
    @Test func aValueShapedLikeACredentialIsMaskedWhateverItsVariableIsCalled() throws {
        let body = String(repeating: "a1B2c3D4", count: 4)
        let shapes = [
            "sk" + "-" + body,
            "ghp" + "_" + body,
            "hf" + "_" + body,
            "AK" + "IA" + String(repeating: "A1B2", count: 4),
            "xox" + "b-" + body,
            "-----BEGIN " + "RSA PRIVATE KEY-----",
        ]
        for shape in shapes {
            #expect(ClusterEnvironmentRenderer.looksLikeCredential(shape), "\(shape.prefix(6))")
            #expect(
                ClusterEnvironmentRenderer.looksLikeCredential("\"Bearer \(shape)\""),
                "inside a longer value")

            let only = compare("export EXAMPLE_SERVICE=\"\(shape)\"\n", "export OTHER=1\n")
            #expect(only.onlyOnSite.first?.name == "EXAMPLE_SERVICE")
            #expect(only.onlyOnSite.first?.masked == true)
            #expect(only.onlyOnSite.first?.value == "<masked>")
            #expect(only.onlyOnSite.first?.profileField == "environment.extraExports")

            let both = compare(
                "export EXAMPLE_SERVICE=\"\(shape)\"\n", "export EXAMPLE_SERVICE=\"plain\"\n")
            #expect(both.changed.first?.masked == true)
            #expect(both.changed.first?.siteValue == "<masked>")
            #expect(both.changed.first?.profileValue == "<masked>")

            for report in [only, both] {
                let text = try json(report) + report.differenceLines.joined()
                    + (report.advisory(code: .environmentFileDrift, siteID: "s") ?? "")
                #expect(!text.contains(shape), "\(shape.prefix(6)) leaked")
            }
        }
        // Ordinary values are not caught by it: paths, numbers, module names,
        // and words that merely contain one of the prefixes.
        for value in [
            "/work/examplelab/models", "2", "Miniforge3", "$HOME/.steerlab", "disk-usage-report",
            "gpu:A100:1", "task-force-alpha-bravo-charlie",
        ] {
            #expect(!ClusterEnvironmentRenderer.looksLikeCredential(value), "\(value)")
        }
        // Nothing the renderer itself writes is caught by it.
        for fixture in ["v1-maximal", "v2-maximal", "example-slurm-site", "v2-extra-exports"] {
            let rendered = ClusterEnvironmentFileComparison.parse(
                try self.fixture("cluster-site-profile", "\(fixture).env.golden.txt"))
            for (name, assignment) in rendered.assignments {
                #expect(
                    !ClusterEnvironmentRenderer.looksLikeCredential(assignment.raw),
                    "\(fixture): \(name)")
            }
        }
    }

    // MARK: States

    @Test func identicalIsDecidedByTheDigestsAlone() throws {
        let render = try fixture("cluster-site-profile", "example-slurm-site.env.golden.txt")
        let same = compare(render, render)
        #expect(same.state == .identical)
        #expect(same.onlyOnSite.isEmpty && same.onlyInProfile.isEmpty && same.changed.isEmpty)
        #expect(same.summary == "identical")
        #expect(same.differenceLines.isEmpty)
        #expect(same.advisory(code: .environmentFileDrift, siteID: "s") == nil)
        #expect(same.plannedInstalledDigest == sha(render))

        // One comment added: not the render any more, though no variable
        // differs — and the report says exactly that rather than `identical`.
        let commented = compare("# kept by hand\n" + render, render)
        #expect(commented.state == .differs)
        #expect(commented.differingVariableNames.isEmpty)
        #expect(commented.uncomparedLineCount == 0)
        #expect(
            commented.summary
                == "warn (differs from the profile's render: no variable differs; only "
                + "comments or spacing do)")
        #expect(commented.differenceLines.contains {
            $0.contains("no compared variable differs")
        })
        // This is where a site lands once its profile has been brought up to
        // it: nothing left to declare, so the advisory names the one step
        // that remains — and says that it changes no value.
        let advisory = try #require(
            commented.advisory(code: .environmentFileDrift, siteID: "example-site"))
        #expect(advisory.contains("Every variable agrees"))
        #expect(advisory.contains("changes no value"))
        #expect(advisory.contains("--site example-site --replace-env-file"))
        #expect(!advisory.contains("declare the site's variables"))
    }

    @Test func theLayerSummarySaysWhatDiffersAndIsAWarning() throws {
        let report = try handKeptReport()
        #expect(
            report.summary
                == "warn (differs from the profile's render: 3 set only on the site, "
                + "\(report.onlyInProfile.count) set only by the profile, and 6 with "
                + "different values)")
        let unknown = ClusterEnvironmentFileReport(
            state: .unknown, path: "~/e", detail: "the SSH connection failed")
        #expect(unknown.summary == "unknown (the SSH connection failed)")
        #expect(unknown.plannedInstalledDigest == nil)
        #expect(ClusterEnvironmentFileReport(state: .absent, path: "~/e").summary == "absent")
        #expect(
            ClusterEnvironmentFileReport(state: .absent, path: "~/e").plannedInstalledDigest
                == "absent")
    }

    // MARK: Reading `export NAME=value`

    @Test func onlyPlainExportsAreReadAndEverythingElseIsCounted() {
        let parsed = ClusterEnvironmentFileComparison.parse(
            """
            # a comment

            export BARE=value
            export EMPTY=
            export DOUBLE="two words"
            export SINGLE='it'\\''s'
            export INDIRECT="$(cat "$HOME/.file")"
              export INDENTED=1
            export\tTABBED=1
            export TRAILING_SPACE=1   \r
            BARE_ASSIGNMENT=1
            export TWO=1 THREE=2
            export COMMENTED=1 # why
            export UNCLOSED="still open
            export ESCAPED_END="ends in a quote\\"
            export 2BAD=1
            export NOEQUALS
            exportNOSPACE=1
            module load CUDA
            if true; then export HIDDEN=1; fi
            """)
        #expect(parsed.order == [
            "BARE", "EMPTY", "DOUBLE", "SINGLE", "INDIRECT", "INDENTED", "TABBED",
            "TRAILING_SPACE",
        ])
        #expect(parsed.assignments["BARE"]?.text == "value")
        #expect(parsed.assignments["EMPTY"]?.text == "")
        #expect(parsed.assignments["DOUBLE"]?.text == "two words")
        #expect(parsed.assignments["DOUBLE"]?.quoting == .double)
        #expect(parsed.assignments["SINGLE"]?.quoting == .single)
        #expect(parsed.assignments["SINGLE"]?.text == "it's")
        #expect(parsed.assignments["INDIRECT"]?.text == #"$(cat "$HOME/.file")"#)
        #expect(parsed.assignments["TRAILING_SPACE"]?.raw == "1")
        #expect(parsed.uncomparedLineCount == 10)

        // A file saved with Windows line ends is still read line by line.
        let crlf = ClusterEnvironmentFileComparison.parse("export A=1\r\nexport B=\"2\"\r\n")
        #expect(crlf.order == ["A", "B"])
        #expect(crlf.assignments["B"]?.text == "2")
        #expect(crlf.uncomparedLineCount == 0)
    }

    /// The value is read to its real end. A line that holds anything after
    /// its first value — a second assignment, a comment, another command — is
    /// counted and never shown, QUOTED first value or not: "begins and ends
    /// with a quote" is true of `export A="x" B_TOKEN="…"` too.
    @Test func aLineThatHoldsMoreThanItsFirstValueIsCountedAndNeverShown() throws {
        let secret = "abc123" + "supersecret"
        let lines = [
            "export FOO=\"x\" MY_TOKEN=\"\(secret)\"",
            "export FOO='x' API_KEY='\(secret)'",
            "export A=\"x\" # the password is \"\(secret)\"",
            "export A='x' # the password is '\(secret)'",
            "export A=1;TOKEN=\(secret)",
            "export A=\"x\";TOKEN=\"\(secret)\"",
            "export A=\"x\"&&TOKEN=\"\(secret)\"",
            "export A=\"x\"\"\(secret)\"",
            "export A='x''\(secret)'",
            "export A=\"x\"\(secret)",
            "export A=x\"\(secret)\"",
            "export A=1#\(secret)",
            "export A=1|\(secret)",
            "export A=1>\(secret)",
            "export A=$(echo)\(secret)",
            "export A=\"$(echo \"x\" MY_TOKEN=\"\(secret)\"",
            "export A=\"${B:-\"x\" MY_TOKEN=\"\(secret)\"",
            "export A=\"`echo x\" MY_TOKEN=\"\(secret)\"",
            "export A=\"x\\\" MY_TOKEN=\"\(secret)",
            "export A='x'\\'' MY_TOKEN=\(secret)",
        ]
        for line in lines {
            #expect(
                ClusterEnvironmentFileComparison.assignment(fromLine: line) == nil,
                "read as one value: \(line.replacingOccurrences(of: secret, with: "…"))")
        }
        let report = compare(
            lines.joined(separator: "\n") + "\n", "export OTHER=1\n")
        #expect(report.uncomparedLineCount == lines.count)
        #expect(report.onlyOnSite.isEmpty)
        #expect(report.changed.isEmpty)
        let everything = try json(report) + report.differenceLines.joined(separator: "\n")
            + (report.advisory(code: .environmentFileDrift, siteID: "s") ?? "")
            + report.planSentence + report.observedSentence
        #expect(!everything.contains(secret))

        // What IS one value still reads as one, whatever it holds.
        let plain: [(line: String, text: String)] = [
            (#"export T="$(cat "$HOME/.steerlab-token")""#, #"$(cat "$HOME/.steerlab-token")"#),
            (#"export A="a \"quoted\" word""#, #"a \"quoted\" word"#),
            (#"export A="${B:-"c d"}""#, #"${B:-"c d"}"#),
            (#"export A="$(echo ')' "(" $(echo "x y"))""#, #"$(echo ')' "(" $(echo "x y"))"#),
            (#"export A="`echo "x y"` z""#, #"`echo "x y"` z"#),
            (#"export A="x # not a comment; nor a second = command""#,
             "x # not a comment; nor a second = command"),
            (#"export A='it is "fine" # here; too'"#, #"it is "fine" # here; too"#),
            (#"export A='a'\''b'\''c'"#, "a'b'c"),
            ("export A=/a/b-c_d.e:f,g=h+i%j@k", "/a/b-c_d.e:f,g=h+i%j@k"),
            ("export A=$HOME/x${Y}z", "$HOME/x${Y}z"),
        ]
        for (line, text) in plain {
            #expect(
                ClusterEnvironmentFileComparison.assignment(fromLine: line)?.text == text,
                "\(line)")
        }
        // Every line the renderer writes is one of them: a render is compared
        // whole, with nothing left uncounted.
        for fixture in [
            "v1-maximal", "v2-maximal", "v2-neutral", "v2-lens-library", "example-slurm-site",
            "v2-extra-exports",
        ] {
            let rendered = ClusterEnvironmentFileComparison.parse(
                try self.fixture("cluster-site-profile", "\(fixture).env.golden.txt"))
            #expect(rendered.uncomparedLineCount == 0, "\(fixture)")
            #expect(!rendered.order.isEmpty, "\(fixture)")
        }
    }

    /// The guard behind the parser. A value that holds a secret-like `NAME=`
    /// of its own is masked whole, under whatever name it sits and on
    /// whichever side — so text that reads as a second assignment is not
    /// shown even where it IS, to a shell, part of one quoted value.
    @Test func aValueThatHoldsASecretLikeAssignmentIsMasked() throws {
        let secret = "abc123" + "supersecret"
        #expect(ClusterEnvironmentRenderer.holdsSecretLikeAssignment("x\" MY_TOKEN=\"\(secret)"))
        #expect(ClusterEnvironmentRenderer.holdsSecretLikeAssignment("--api_key=\(secret)"))
        #expect(ClusterEnvironmentRenderer.holdsSecretLikeAssignment("a=1 Password=\(secret)"))
        #expect(!ClusterEnvironmentRenderer.holdsSecretLikeAssignment("--partition=gpu --mem=8G"))
        #expect(!ClusterEnvironmentRenderer.holdsSecretLikeAssignment("/work/token/store"))
        #expect(!ClusterEnvironmentRenderer.holdsSecretLikeAssignment("TOKEN"))

        let only = compare(
            "export EXAMPLE_ARGS=\"--user=me MY_TOKEN=\(secret)\"\n", "export OTHER=1\n")
        #expect(only.onlyOnSite.first?.name == "EXAMPLE_ARGS")
        #expect(only.onlyOnSite.first?.masked == true)
        #expect(only.onlyOnSite.first?.value == "<masked>")
        let both = compare(
            "export EXAMPLE_ARGS=\"--user=me MY_TOKEN=\(secret)\"\n",
            "export EXAMPLE_ARGS=\"--user=me\"\n")
        #expect(both.changed.first?.masked == true)
        #expect(both.changed.first?.siteValue == "<masked>")
        #expect(both.changed.first?.profileValue == "<masked>")
        for report in [only, both] {
            let text = try json(report) + report.differenceLines.joined(separator: "\n")
            #expect(!text.contains(secret))
        }
    }

    @Test func quotingAloneIsNotADifferenceUnlessItChangesTheMeaning() {
        func same(_ lhs: String, _ rhs: String) -> Bool {
            compare("export V=\(lhs)\n", "export V=\(rhs)\n# render\n").changed.isEmpty
        }
        #expect(same("80G", #""80G""#))
        #expect(same("'80G'", #""80G""#))
        #expect(same(#""$HOME/x""#, "$HOME/x"))
        #expect(!same(#"'$HOME/x'"#, #""$HOME/x""#))
        #expect(!same("80G", "64G"))
        #expect(!same(#""a b""#, #""a  b""#))
    }

    // MARK: Reading the installed file

    private func result(_ lines: [String], exit: Int32 = 0) -> ClusterShellResult {
        ClusterShellResult(exitCode: exit, lines: lines)
    }

    @Test func theReadIsParsedByItsMarkersAndNeverGuesses() {
        typealias Comparison = ClusterEnvironmentFileComparison
        let digest = String(repeating: "ab", count: 32)
        // A login shell's banner before the markers changes nothing.
        let present = Comparison.installedFile(
            from: result([
                "Welcome to the cluster", "STEERLAB_ENV_FILE_STATE=present",
                "STEERLAB_ENV_FILE_SHA256=\(digest.uppercased())", "STEERLAB_ENV_FILE_BEGIN",
                "# header", "export A=1", "", "STEERLAB_ENV_FILE_END",
            ]), envFile: "~/e")
        #expect(present == .present(text: "# header\nexport A=1\n", sha256: digest))

        #expect(
            Comparison.installedFile(
                from: result(["STEERLAB_ENV_FILE_STATE=absent"]), envFile: "~/e") == .absent)

        func reason(_ lines: [String], exit: Int32 = 0) -> String {
            guard case .unknown(let reason) = Comparison.installedFile(
                from: result(lines, exit: exit), envFile: "~/e")
            else { return "(not unknown)" }
            return reason
        }
        #expect(reason([], exit: 255) == "the SSH connection failed, so ~/e was not read")
        #expect(reason([], exit: 1) == "the site did not answer the read of ~/e (exit 1)")
        #expect(
            reason(["STEERLAB_ENV_FILE_STATE=unreadable"])
                == "~/e exists but is not a readable regular file")
        #expect(
            reason([
                "STEERLAB_ENV_FILE_STATE=present", "STEERLAB_ENV_FILE_SHA256=",
                "STEERLAB_ENV_FILE_BEGIN", "export A=1", "", "STEERLAB_ENV_FILE_END",
            ]).contains("no sha256 tool"))
        #expect(
            reason([
                "STEERLAB_ENV_FILE_STATE=present", "STEERLAB_ENV_FILE_SHA256=\(digest)",
                "STEERLAB_ENV_FILE_BEGIN", "export A=1",
            ]) == "the read of ~/e was cut short")
    }

    /// The read command is run for real, against a real file, by a real
    /// shell: the digest it prints is the file's SHA-256 and the text it
    /// returns is the file's text, whether or not the file ends in a newline.
    @Test func theReadCommandReturnsTheFilesDigestAndText() throws {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-env-file-read-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        func read(_ path: String) throws -> ClusterInstalledEnvironmentFile {
            let process = Process()
            process.executableURL = URL(filePath: "/bin/bash")
            process.arguments = ["-c", ClusterEnvironmentFileComparison.readCommand(envFile: path)]
            let pipe = Pipe()
            process.standardOutput = pipe
            process.standardError = Pipe()
            try process.run()
            let output = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            var lines = String(decoding: output, as: UTF8.self)
                .split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
            if lines.last == "" { lines.removeLast() }
            return ClusterEnvironmentFileComparison.installedFile(
                from: ClusterShellResult(exitCode: process.terminationStatus, lines: lines),
                envFile: path)
        }

        // One line: it rides as a single quoted argument through the account's
        // login shell, and a csh-family shell refuses a quoted string that
        // spans lines.
        #expect(
            !ClusterEnvironmentFileComparison.readCommand(envFile: "~/steerlab-cluster.env")
                .contains("\n"))

        let withNewline = "# kept by hand\nexport A=\"$HOME/x\"\n\nexport B='two words'\n"
        let first = directory.appending(component: "with newline.env")
        try withNewline.write(to: first, atomically: true, encoding: .utf8)
        #expect(try read(first.path) == .present(text: withNewline, sha256: sha(withNewline)))

        // No final newline: the digest is of the bytes as they are; the text
        // gains the newline every line-wise comparison assumes.
        let bare = "export A=1"
        let second = directory.appending(component: "bare.env")
        try bare.write(to: second, atomically: true, encoding: .utf8)
        #expect(try read(second.path) == .present(text: bare + "\n", sha256: sha(bare)))

        #expect(try read(directory.appending(component: "missing.env").path) == .absent)
        guard case .unknown = try read(directory.path) else {
            Issue.record("a directory is not a readable regular file")
            return
        }

        // …and as it really travels: the last word of the ssh argv is what
        // the account's LOGIN shell is handed, whatever that shell is. Run it
        // through `sh` and through `tcsh` (a csh-family login shell is common
        // on clusters), with an empty HOME so no start-up file of this
        // machine's is read.
        let site = ClusterSiteProfile(
            name: "Read",
            transport: .ssh(
                host: "login.example.edu", proxyJump: nil, remotePort: 8080,
                vpnExpected: false),
            topology: .loginDaemon)
        let remote = try #require(
            ClusterProvisioner.sshRemoteArgv(
                site: site,
                remoteWords: [
                    "bash", "-lc",
                    ClusterEnvironmentFileComparison.readCommand(envFile: first.path),
                ]
            ).last)
        for loginShell in ["/bin/sh", "/bin/tcsh"]
        where FileManager.default.isExecutableFile(atPath: loginShell) {
            let process = Process()
            process.executableURL = URL(filePath: loginShell)
            process.arguments = ["-c", remote]
            process.environment = ["HOME": directory.path, "PATH": "/usr/bin:/bin"]
            let pipe = Pipe()
            process.standardOutput = pipe
            process.standardError = Pipe()
            try process.run()
            let output = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            var lines = String(decoding: output, as: UTF8.self)
                .split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
            if lines.last == "" { lines.removeLast() }
            #expect(
                ClusterEnvironmentFileComparison.installedFile(
                    from: ClusterShellResult(exitCode: process.terminationStatus, lines: lines),
                    envFile: first.path)
                    == .present(text: withNewline, sha256: sha(withNewline)),
                "through \(loginShell)")
        }
    }
}
