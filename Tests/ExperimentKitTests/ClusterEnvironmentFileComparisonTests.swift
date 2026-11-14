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
        // it: a storage role for the lens folder, `extraExports` for the
        // rest — except the one whose name is a secret's, which the profile
        // does not carry and nothing says to declare.
        #expect(report.onlyOnSite.map(\.name) == [
            "STEERLAB_MAX_LOADED_MODELS", "STEERLAB_LENS_LIBRARY_ROOT",
            "EXAMPLE_PROVIDER_API_KEY", "TOKENIZERS_PARALLELISM",
        ])
        #expect(report.onlyOnSite.map(\.profileField) == [
            "environment.extraExports", "constraints.storageRoots.lensLibrary",
            nil, "environment.extraExports",
        ])
        // A name assigned twice holds its LAST value once the file is sourced.
        #expect(report.onlyOnSite[0].value == "3")
        #expect(report.onlyOnSite[2].masked)
        #expect(report.onlyOnSite[2].value == "<masked>")
        // Masked for display (its name holds TOKEN), and declarable all the same.
        #expect(report.onlyOnSite[3].masked)
        #expect(report.droppedByReplacement == ["EXAMPLE_PROVIDER_API_KEY"])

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
                == "warn (differs from the profile's render: 4 set only on the site, "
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

    @Test func theReadIsParsedByItsMarkersAndNeverGuesses() throws {
        typealias Comparison = ClusterEnvironmentFileComparison
        let text = "# header\nexport A=1\n"
        let digest = sha(text)
        let answer = environmentFileReadAnswer(text)
        // A login shell's banner before the markers changes nothing, and
        // neither does the case the digest arrives in.
        let present = Comparison.installedFile(
            from: result(
                ["Welcome to the cluster"]
                    + answer.map {
                        $0.hasPrefix("STEERLAB_ENV_FILE_SHA256=")
                            ? "STEERLAB_ENV_FILE_SHA256=\(digest.uppercased())" : $0
                    }),
            envFile: "~/e")
        #expect(present == .present(text: text, sha256: digest))

        #expect(
            Comparison.installedFile(
                from: result(["STEERLAB_ENV_FILE_STATE=absent"]), envFile: "~/e") == .absent())
        // A link is reported with where it points, present or not.
        #expect(
            Comparison.installedFile(
                from: result(environmentFileReadAnswer(text, linkTarget: "/shared/lab.env")),
                envFile: "~/e")
                == .present(text: text, sha256: digest, linkTarget: "/shared/lab.env"))
        #expect(
            Comparison.installedFile(
                from: result(environmentFileReadAnswer(nil, linkTarget: "/gone/lab.env")),
                envFile: "~/e") == .absent(linkTarget: "/gone/lab.env"))

        func unknown(_ lines: [String], exit: Int32 = 0)
            -> (reason: String, cause: ClusterEnvironmentFileReport.Cause?)
        {
            guard case .unknown(let reason, let cause) = Comparison.installedFile(
                from: result(lines, exit: exit), envFile: "~/e")
            else { return ("(not unknown)", nil) }
            return (reason, cause)
        }
        #expect(unknown([], exit: 255).reason == "the SSH connection failed, so ~/e was not read")
        #expect(unknown([], exit: 255).cause == .connection)
        #expect(
            unknown([], exit: 1).reason == "the site did not answer the read of ~/e (exit 1)")
        // Unreadable is said to be unreadable — not "no sha256 tool".
        #expect(
            unknown(["STEERLAB_ENV_FILE_STATE=unreadable"]).reason
                == "~/e exists and this account cannot read it")
        #expect(unknown(["STEERLAB_ENV_FILE_STATE=unreadable"]).cause == .unreadable)
        #expect(
            unknown(["STEERLAB_ENV_FILE_STATE=directory"]).reason
                == "~/e is a directory, not a file")
        #expect(unknown(["STEERLAB_ENV_FILE_STATE=directory"]).cause == .directory)
        let noDigest = unknown(
            answer.map { $0.hasPrefix("STEERLAB_ENV_FILE_SHA256=") ? "STEERLAB_ENV_FILE_SHA256=" : $0 })
        #expect(noDigest.reason.contains("no sha256 tool"))
        #expect(noDigest.cause == .noDigestTool)

        // What arrives is the file the site identified, or it is `unknown`:
        // never compared. Cut short…
        #expect(unknown(Array(answer.dropLast())).reason == "the read of ~/e was cut short")
        #expect(unknown(Array(answer.dropLast())).cause == .notIntact)
        // …a line from another stream landing between the markers…
        let begin = try #require(answer.firstIndex(of: "STEERLAB_ENV_FILE_BEGIN"))
        var stray = answer
        stray.insert("Warning: Permanently added the host key.", at: begin + 1)
        #expect(unknown(stray).cause == .notIntact)
        var strayThatDecodes = answer
        strayThatDecodes.insert("QUJD", at: begin + 1)
        #expect(unknown(strayThatDecodes).cause == .notIntact)
        #expect(unknown(strayThatDecodes).reason.contains("byte(s) of a file of \(text.utf8.count)"))
        // …a size that is not the size of what arrived…
        let wrongSize = answer.map {
            $0.hasPrefix("STEERLAB_ENV_FILE_BYTES=") ? "STEERLAB_ENV_FILE_BYTES=3" : $0
        }
        #expect(unknown(wrongSize).cause == .notIntact)
        // …the right size and other bytes (the file changed while it was read)…
        let otherBytes = environmentFileReadAnswer("# header\nexport A=2\n").map {
            $0.hasPrefix("STEERLAB_ENV_FILE_SHA256=") ? "STEERLAB_ENV_FILE_SHA256=\(digest)" : $0
        }
        #expect(unknown(otherBytes).reason.contains("does not have the digest the site reported"))
        // …and a site with no tool to send it with.
        let noBody = Array(answer[...begin]) + ["", "STEERLAB_ENV_FILE_END"]
        #expect(unknown(noBody).reason.contains("no base64 tool"))
    }

    /// The read command is run for real, against a real file, by a real
    /// shell: the digest it prints is the file's SHA-256 and the text it
    /// returns is the file's text, whether or not the file ends in a newline.
    @Test func theReadCommandReturnsTheFilesDigestAndText() throws {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-env-file-read-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        func read(_ path: String, home: String? = nil) throws -> ClusterInstalledEnvironmentFile {
            let process = Process()
            process.executableURL = URL(filePath: "/bin/bash")
            process.arguments = ["-c", ClusterEnvironmentFileComparison.readCommand(envFile: path)]
            if let home { process.environment = ["HOME": home, "PATH": "/usr/bin:/bin"] }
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

        // The bytes arrive as they are, whatever they are: no final newline,
        // Windows line ends, a last byte that is a bare carriage return, an
        // escape sequence, and a line that reads like the read's own end
        // marker. Each is the file, byte for byte, with its own digest.
        for (name, text) in [
            ("bare.env", "export A=1"),
            ("crlf.env", "export A=1\r\nexport B=\"2\"\r\n"),
            ("cr-last.env", "export A=1\nexport B=2\r"),
            ("escape.env", "export B=\u{1B}[31mred\n"),
            ("marker.env", "export A=1\nSTEERLAB_ENV_FILE_END\nexport B=2\n"),
            ("empty.env", ""),
        ] {
            let url = directory.appending(component: name)
            try Data(text.utf8).write(to: url)
            #expect(try read(url.path) == .present(text: text, sha256: sha(text)), "\(name)")
        }

        #expect(try read(directory.appending(component: "missing.env").path) == .absent())
        guard case .unknown(_, .directory) = try read(directory.path) else {
            Issue.record("a directory is said to be a directory")
            return
        }
        // A file this account cannot read is said to be unreadable.
        let locked = directory.appending(component: "locked.env")
        try "export A=1\n".write(to: locked, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o000], ofItemAtPath: locked.path)
        if !FileManager.default.isReadableFile(atPath: locked.path) {
            guard case .unknown(let reason, .unreadable) = try read(locked.path) else {
                Issue.record("an unreadable file is said to be unreadable")
                return
            }
            #expect(reason.contains("cannot read it"))
        }

        // A symbolic link is reported as one, with where it points — when its
        // target is there, and when it is not.
        let link = directory.appending(component: "link.env")
        try FileManager.default.createSymbolicLink(
            atPath: link.path, withDestinationPath: first.path)
        #expect(
            try read(link.path)
                == .present(text: withNewline, sha256: sha(withNewline), linkTarget: first.path))
        let dangling = directory.appending(component: "dangling.env")
        try FileManager.default.createSymbolicLink(
            atPath: dangling.path, withDestinationPath: "/nonexistent/lab.env")
        #expect(try read(dangling.path) == .absent(linkTarget: "/nonexistent/lab.env"))

        // `~/` is the account's home on the site, also when the rest of the
        // path holds a space or a quote.
        let nested = directory.appending(components: "my dir", "it's.env")
        try FileManager.default.createDirectory(
            at: nested.deletingLastPathComponent(), withIntermediateDirectories: true)
        try withNewline.write(to: nested, atomically: true, encoding: .utf8)
        #expect(
            try read("~/my dir/it's.env", home: directory.path)
                == .present(text: withNewline, sha256: sha(withNewline)))
        #expect(try read("~/my dir/none.env", home: directory.path) == .absent())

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

    // MARK: The fix round (review findings 3, 4, 8, 13; AF2)

    /// Masking catches the forms a cluster environment file is most likely to
    /// hold: a user and password inside a URL, a long run of hexadecimal or
    /// of base64, and names with PASS, PWD, or AUTH in them. Liberal on
    /// purpose — and still not so liberal that a path or a walltime is hidden.
    @Test func maskingCatchesTheCommonCases() throws {
        let word = "hunter" + "2"
        let hex = String(repeating: "0a1B", count: 10)
        let opaque = String(repeating: "aB3dE6gH", count: 5)
        let shapes = [
            "http://user:\(word)@proxy.example:3128",
            "https://bot:\(word)@pypi.example/simple",
            hex,
            "prefix-\(hex)-suffix",
            opaque,
            "Bearer \(opaque)",
        ]
        for shape in shapes {
            #expect(ClusterEnvironmentRenderer.looksLikeCredential(shape), "\(shape.prefix(12))")
            let report = compare("export EXAMPLE_SERVICE=\"\(shape)\"\n", "export OTHER=1\n")
            #expect(report.onlyOnSite.first?.masked == true)
            let text = try json(report) + report.differenceLines.joined(separator: "\n")
            #expect(!text.contains(shape), "\(shape.prefix(12)) leaked")
        }
        for name in ["MYSQL_PWD", "SMTP_PASS", "EXAMPLE_AUTH", "smtp_pass", "ProxyAuth"] {
            #expect(ClusterEnvironmentRenderer.isSecretLikeName(name), "\(name)")
            let report = compare("export \(name)=\(word)\n", "export OTHER=1\n")
            #expect(report.onlyOnSite.first?.value == "<masked>", "\(name)")
            #expect(!(try json(report)).contains(word), "\(name)")
        }
        // Not caught: what an environment file ordinarily holds.
        for value in [
            "/work/examplelab/models/huggingface/hub/a-long-but-ordinary-folder-name",
            "$HOME/envs/steerlab/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "https://proxy.example:3128", "http://user@proxy.example", "24:00:00",
            "L4:24,A100:80,H100:80", "task-force-alpha-bravo-charlie-delta-echo-foxtrot-golf",
            "/scratch/${USER:-$(id -un)}/steerlab-workspace", "0123456789abcdef",
        ] {
            #expect(!ClusterEnvironmentRenderer.looksLikeCredential(value), "\(value)")
        }
    }

    /// **Final review 5.** The seven installed lines the review found shown
    /// as written, each as a whole line of a file. Five are now masked: a
    /// password after an empty user in a URL, a token given as a URL's user,
    /// a `--token` flag with a space, an authorization header's scheme, and
    /// a name with `CRED` in it. (The shapes are assembled here, so that
    /// this file holds nothing a secret scanner would stop on.)
    @Test func theReviewsCredentialShapesAreMasked() throws {
        let word = "hunter" + "2"
        let asUser = "gl" + "pat-abcdefghij0123456789"
        let masked: [(line: String, secret: String)] = [
            ("export REDIS_URL=redis://:\(word)@cache.example:6379/0", word),
            ("export GIT_URL=https://\(asUser)@gitlab.example/x.git", asUser),
            ("export EXTRA_ARGS=\"--token \(word)\(word)\"", word),
            ("export HDR=\"Authorization: Bearer abc123def456\"", "abc123def456"),
            ("export CREDS=user:\(word)", word),
        ]
        for (line, secret) in masked {
            let report = compare(line + "\n", "export OTHER=1\n")
            let variable = try #require(report.onlyOnSite.first, "\(line.prefix(18))")
            #expect(variable.masked, "\(variable.name)")
            #expect(variable.value == "<masked>", "\(variable.name)")
            let text = try json(report) + report.differenceLines.joined(separator: "\n")
                + (report.advisory(code: .environmentFileDrift, siteID: "s") ?? "")
            #expect(!text.contains(secret), "\(variable.name) leaked")
        }
        // The rule behind each, on its own.
        for value in [
            "redis://:\(word)@cache.example:6379/0",
            "https://\(asUser)@gitlab.example/x.git",
            "--token \(word)\(word)", "--password=\(word)", "--api-token \(word)",
            "Authorization: Bearer abc123def456", "Authorization: Basic dXNlcjpwYXNz",
        ] {
            #expect(ClusterEnvironmentRenderer.looksLikeCredential(value), "\(value.prefix(14))")
        }
        #expect(ClusterEnvironmentRenderer.isSecretLikeName("CREDS"))
        #expect(ClusterEnvironmentRenderer.isSecretLikeName("aws_creds_profile"))
        // `CRED` masks for display only: what `environment.extraExports`
        // refuses is as it was.
        #expect(ClusterEnvironmentRenderer.secretWord(inDeclaredName: "CREDS") == nil)
        #expect(!ClusterEnvironmentRenderer.secretNameWords.contains("CRED"))
        #expect(ClusterEnvironmentRenderer.secretWord(inDeclaredName: "AWS_CREDENTIALS")
            == "CREDENTIAL")

        // Not caught by the new rules: a flag that names where a secret is,
        // a short user in a URL, a host and port, and ordinary words.
        for value in [
            "--token-file /work/examplelab/token", "--password-stdin", "--partition=gpu",
            "https://someone@git.example/x.git", "https://proxy.example:3128",
            "http://user@proxy.example", "a basic-auth proxy", "a basic setup", "Basic",
            "Bearer", "BasicAuth on",
        ] {
            #expect(!ClusterEnvironmentRenderer.looksLikeCredential(value), "\(value)")
        }

        // Two of the review's seven have no shape that a rule here
        // recognizes, and are still shown as written: a password that holds
        // a slash, and a secret that is a folder of a URL. Masking is a
        // fence, not a detector. A rule that catches either changes these
        // two lines knowingly.
        for line in [
            "export IDX=https://user:pa/ss@host/simple",
            "export HOOK=https://hooks.chat.example/services/T00000000/B00000000/"
                + "abcdefghijklmnopqrstuvwx",
        ] {
            let report = compare(line + "\n", "export OTHER=1\n")
            #expect(report.onlyOnSite.first?.masked == false, "\(line.prefix(18))")
        }
    }

    /// **Second review 7.** Two more forms of a secret after a flag. The
    /// value may be inside quotes of its own (`--token "…"`, `--token '…'`),
    /// which the rule used to stop at. And `--pass`, `--secret`, and
    /// `--api-key` are flags of the same kind as `--token` and `--password`,
    /// with `=` or a space. A flag that goes on is still not one of them.
    @Test func aSecretAfterAFlagIsMaskedInItsOtherForms() throws {
        let word = "hunter" + "2"
        let lines: [String] = [
            "export EXTRA_ARGS='--token \"\(word)\(word)\"'",
            "export EXTRA_ARGS=\"--token '\(word)\(word)'\"",
            "export EXTRA_ARGS=\"--verbose --pass \(word)\"",
            "export EXTRA_ARGS=\"--secret \(word) --verbose\"",
            "export EXTRA_ARGS=\"--api-key \(word)\"",
        ]
        for line in lines {
            let report = compare(line + "\n", "export OTHER=1\n")
            let variable = try #require(report.onlyOnSite.first, "\(line.prefix(26))")
            #expect(variable.masked, "\(line.prefix(26))")
            #expect(variable.value == "<masked>", "\(line.prefix(26))")
            let text = try json(report) + report.differenceLines.joined(separator: "\n")
            #expect(!text.contains(word), "\(line.prefix(26)) leaked")
        }
        for value in [
            "--token \"\(word)\(word)\"", "--token '\(word)\(word)'",
            "--password=\"\(word)\"", "--password '\(word)'",
            "--pass \(word)", "--pass=\(word)", "--secret \(word)", "--secret=\(word)",
            "--api-key \(word)", "--api-key=\(word)", "--api_key \(word)", "--apikey \(word)",
            "--db-pass \(word)", "--client-secret '\(word)'", "--API-KEY \(word)",
            // What was masked before still is.
            "--token \(word)\(word)", "--password=\(word)", "--api-token \(word)",
        ] {
            #expect(ClusterEnvironmentRenderer.looksLikeCredential(value), "\(value.prefix(16))")
        }
        // A flag that goes on, a flag that merely holds one of the words,
        // and a flag with nothing after it are not masked.
        for value in [
            "--token-file /work/examplelab/token", "--password-stdin", "--max-tokens 100",
            "--pass-through x", "--secret-file /work/examplelab/s", "--api-key-file /x",
            "--bypass x", "--compass north", "--passes 3", "--tokens 4", "--token \"\"",
            "--token", "--partition=gpu --mem=8G",
        ] {
            #expect(!ClusterEnvironmentRenderer.looksLikeCredential(value), "\(value)")
        }
    }

    /// What the plan tells a person to do must be possible. A variable only
    /// the site sets is told to be declared only when the profile would
    /// accept its name; one the profile refuses is said to be dropped by a
    /// replacement; one that is merely masked for display is told to be
    /// declared, with a word that its value is not shown.
    @Test func whatThePlanSaysToDoCanBeDone() throws {
        let report = compare(
            """
            export HF_TOKEN=abcdefgh
            export TOKENIZERS_PARALLELISM=false
            export HF_TOKEN_PATH="$HOME/.hf-token"
            export EXAMPLE_LAB_MODE=fast
            export HF_HOME=/work/examplelab/models

            """, "export OTHER=1\n")
        #expect(report.onlyOnSite.map(\.name) == [
            "HF_TOKEN", "TOKENIZERS_PARALLELISM", "HF_TOKEN_PATH", "EXAMPLE_LAB_MODE", "HF_HOME",
        ])
        #expect(report.onlyOnSite.map(\.profileField) == [
            nil, "environment.extraExports", "environment.extraExports",
            "environment.extraExports", "constraints.storageRoots.hfCache",
        ])
        #expect(report.onlyOnSite.map(\.masked) == [true, true, true, false, false])
        #expect(report.droppedByReplacement == ["HF_TOKEN"])
        // Every name the block says to declare in `extraExports` decodes there.
        for variable in report.onlyOnSite
        where variable.profileField == ClusterEnvironmentRenderer.extraExportsField {
            #expect(
                ClusterSiteProfile.extraExportRefusal([.init(name: variable.name, value: "x")])
                    == nil, "\(variable.name)")
        }
        #expect(
            ClusterSiteProfile.extraExportRefusal([.init(name: "HF_TOKEN", value: "x")])?.code
                == "extraExportNameSecret")

        let lines = report.differenceLines
        #expect(lines.contains(
            "    HF_TOKEN=<masked> — the profile does not carry it (its name is a secret's): "
                + "a replacement drops it from the file, and the old file is kept beside "
                + "the new one"))
        #expect(lines.contains(
            "    TOKENIZERS_PARALLELISM=<masked> — declare it in environment.extraExports; "
                + "its value is not shown here"))
        #expect(lines.contains(
            "    EXAMPLE_LAB_MODE=fast — declare it in environment.extraExports"))
        #expect(lines.contains(
            "    HF_HOME=/work/examplelab/models — declare it as "
                + "constraints.storageRoots.hfCache"))
        #expect(!lines.contains { $0.contains("HF_TOKEN=") && $0.contains("declare it") })

        let advisory = try #require(report.advisory(code: .environmentFileDrift, siteID: "s"))
        #expect(advisory.hasSuffix(
            " The profile does not carry HF_TOKEN: its name is a secret's, so declaring it "
                + "is refused, and a replacement drops it from the file."))
        // The block says so as data: no field for a name the profile refuses.
        let block = try json(report)
        #expect(!block.contains("\"profileField\" : null"))
        let decoded = try #require(
            JSONSerialization.jsonObject(with: Data(block.utf8)) as? [String: Any])
        let onlyOnSite = try #require(decoded["onlyOnSite"] as? [[String: Any]])
        #expect(onlyOnSite[0]["profileField"] == nil)
        #expect(onlyOnSite[1]["profileField"] as? String == "environment.extraExports")
    }

    /// "Agrees" is said only when a shell would agree. A `~` expands only in
    /// a bare value; a backslash means something different bare, in double
    /// quotes, and in single quotes; and a line that ends in a carriage
    /// return gives its variable another value than the one written.
    @Test func agreesIsSaidOnlyWhenAShellWouldAgree() throws {
        func changed(_ site: String, _ profile: String) -> Bool {
            !compare("export V=\(site)\n", "export V=\(profile)\n# render\n").changed.isEmpty
        }
        #expect(changed("~/cache", #""~/cache""#))
        #expect(changed("~/cache", "'~/cache'"))
        #expect(!changed(#""~/cache""#, "'~/cache'"))
        #expect(!changed("~/cache", "~/cache"))
        #expect(changed(#"a\b"#, #""a\b""#))
        #expect(changed(#""a\b""#, #"'a\b'"#))
        #expect(!changed(#""a\b""#, #""a\b""#))
        #expect(!changed("/plain/path", #""/plain/path""#))

        // Windows line ends: every value differs, and is said to.
        let render = "export A=\"1\"\nexport B=\"two words\"\n"
        let crlf = compare("export A=\"1\"\r\nexport B=\"two words\"\r\n", render)
        #expect(crlf.changed.map(\.name) == ["A", "B"])
        #expect(crlf.changed.first?.siteValue == "\"1\" followed by a carriage return")
        #expect(crlf.changed.first?.profileValue == "\"1\"")
        #expect(crlf.uncomparedLineCount == 0)
        let advisory = try #require(crlf.advisory(code: .environmentFileDrift, siteID: "s"))
        #expect(!advisory.contains("Every variable agrees"))
        #expect(!advisory.contains("changes no value"))

        // "Replacing changes no value" is said for comments and spacing only.
        let commentsOnly = compare("# kept by hand\n" + render, render)
        #expect(commentsOnly.changed.isEmpty)
        #expect(
            try #require(commentsOnly.advisory(code: .environmentFileDrift, siteID: "s"))
                .contains("Every variable agrees, so replacing the file with the profile's "
                    + "render changes no value"))

        // A bare carriage return inside a line is not read as a line end.
        let bareCR = compare("export A=1\rexport B=2\n", "export OTHER=1\n")
        #expect(bareCR.onlyOnSite.isEmpty)
        #expect(bareCR.uncomparedLineCount == 1)
    }

    /// **Final review 6.** Three lines the comparison read differently from
    /// a shell. In the first two, bash ends the value early and the rest of
    /// the line is a comment, and the client showed the comment as part of
    /// the value: a plain `{` inside `${…}` was counted as nesting, and a
    /// quote followed by a combining mark or a joiner was one Character that
    /// is not a quote. Each is now a line that is counted and never shown.
    /// In the third, a bare `{a,b}` was said to agree with a quoted one.
    @Test func aLineIsReadAsAShellReadsItInThreeMoreCases() throws {
        let secret = "hunter" + "2"
        let lines = [
            "export A=\"${B:-{}\" # pw \(secret) \"}\"",
            "export A='x'\u{301} # the password is \(secret)'",
            "export A='x'\u{200D} # the password is \(secret)'",
            "export A=\"x\"\u{301} # the password is \(secret)\"",
            "export A=\"x\"\u{200D} # the password is \(secret)\"",
        ]
        for line in lines {
            #expect(
                ClusterEnvironmentFileComparison.assignment(fromLine: line) == nil,
                "read as one value: \(line.replacingOccurrences(of: secret, with: "…"))")
        }
        let report = compare(lines.joined(separator: "\n") + "\n", "export OTHER=1\n")
        #expect(report.uncomparedLineCount == lines.count)
        #expect(report.onlyOnSite.isEmpty)
        let everything = try json(report) + report.differenceLines.joined(separator: "\n")
            + (report.advisory(code: .environmentFileDrift, siteID: "s") ?? "")
            + report.planSentence + report.observedSentence
        #expect(!everything.contains(secret))

        // What is one value to a shell is still read as one: a brace inside
        // `${…}` that the first `}` closes, with a literal `}` after it, and
        // a mark that is inside the quotes.
        let plain: [(line: String, text: String)] = [
            (#"export A="${B:-{}""#, "${B:-{}"),
            (#"export A="${B:-{x}}""#, "${B:-{x}}"),
            (#"export A="${B:-${C:-{}}}""#, "${B:-${C:-{}}}"),
            (#"export A="$( (echo a) )""#, "$( (echo a) )"),
            ("export A='caf\u{65}\u{301}'", "caf\u{65}\u{301}"),
            ("export A=\"x\u{301}\"", "x\u{301}"),
            ("export A=x\u{301}", "x\u{301}"),
        ]
        for (line, text) in plain {
            let read = ClusterEnvironmentFileComparison.assignment(fromLine: line)?.text
            #expect(
                read.map { Array($0.unicodeScalars) } == Array(text.unicodeScalars), "\(line)")
        }

        // Braces expand only in a bare value: `export A={a,b}` leaves `b`.
        func changed(_ site: String, _ profile: String) -> Bool {
            !compare("export V=\(site)\n", "export V=\(profile)\n# render\n").changed.isEmpty
        }
        #expect(changed("{a,b}", #""{a,b}""#))
        #expect(changed("{a,b}", "'{a,b}'"))
        #expect(changed("x{1..3}", #""x{1..3}""#))
        #expect(!changed("{a,b}", "{a,b}"))
        #expect(!changed(#""{a,b}""#, "'{a,b}'"))
        // A comma or a brace alone expands nothing, and `${…}` is not a brace
        // expansion.
        #expect(!changed("a,b", #""a,b""#))
        #expect(!changed("{a}", #""{a}""#))
        #expect(!changed("L4:24,A100:80", #""L4:24,A100:80""#))
        #expect(!changed("${HOME}/a,b", #""${HOME}/a,b""#))
    }

    /// No control character of the installed file reaches a shown value: an
    /// escape sequence cannot recolour a terminal or rewrite a transcript.
    @Test func controlCharactersNeverReachAShownValue() throws {
        let report = compare(
            "export A=\"x\u{07}y\"\nexport C=\"\u{9B}31mred\"\n",
            "export A=\"other\"\n")
        let text = try json(report) + report.differenceLines.joined(separator: "\n")
            + (report.advisory(code: .environmentFileDrift, siteID: "s") ?? "")
        #expect(!text.unicodeScalars.contains {
            $0 != "\n" && ClusterEnvironmentFileComparison.isControl($0)
        })
        // A line that holds one is counted, not read.
        #expect(report.uncomparedLineCount == 2)
        #expect(ClusterEnvironmentFileComparison.displayable("a\u{1B}[31mb\u{7F}c") == "a[31mbc")
        // A tab is the one control character a line may hold and still be
        // read. It is not shown either: every shown value is stripped.
        let tabbed = compare("export A=\"x\ty\"\n", "export A=\"other\"\n")
        #expect(tabbed.uncomparedLineCount == 0)
        #expect(tabbed.changed.first?.siteValue == "\"xy\"")
        #expect(!(try json(tabbed)).contains("\\t"))
    }

    /// What is WRITTEN TO DISK on the Mac carries the difference by variable
    /// name and profile field only — no value from either side.
    @Test func theRecordedDifferenceHoldsNoValue() throws {
        let report = try handKeptReport()
        let shown = report.differenceLines
        let recorded = report.recordedDifferenceLines
        #expect(shown.count == recorded.count)
        var values: [String] = []
        for variable in report.onlyOnSite + report.onlyInProfile where !variable.masked {
            values.append(variable.value)
        }
        for variable in report.changed where !variable.masked {
            values += [variable.siteValue, variable.profileValue]
        }
        #expect(values.count > 20)
        // Values of two characters or fewer ("1", "30") are too short to
        // tell from a count or a digest; the form of the line is asserted
        // below, which holds for them too.
        for value in values where value.count > 2 {
            #expect(!recorded.contains { $0.contains(value) }, "recorded: \(value)")
            #expect(shown.contains { $0.contains(value) }, "shown: \(value)")
        }
        // Every variable is still there by name, with its field or what
        // becomes of it, and no line carries `=` or a quoted value.
        for name in report.differingVariableNames {
            #expect(recorded.contains { $0.hasPrefix("    \(name) ") }, "\(name)")
        }
        for line in recorded where line.hasPrefix("    ") {
            #expect(!line.contains("="), "\(line)")
            #expect(!line.contains("\""), "\(line)")
            #expect(!line.contains(": site "), "\(line)")
        }
        // A transcript is made recordable by replacing exactly those lines.
        let transcript = ["bootstrap: materializing", "bootstrap: \(report.planSentence)"]
            + shown.map { "bootstrap:" + $0 } + ["$ ssh example", "[envFile] KEEP"]
        let recordable = ClusterEnvironmentFileReport.recordable(
            transcript, environmentFile: report)
        #expect(recordable == ["bootstrap: materializing", "bootstrap: \(report.planSentence)"]
            + recorded.map { "bootstrap (names only):" + $0 }
            + ["$ ssh example", "[envFile] KEEP"])
        // The recorded form is not the live form: a live difference line is
        // what the operation store refuses to write at all.
        #expect(!recordable.contains {
            $0.hasPrefix(ClusterEnvironmentFileReport.differenceLinePrefix)
        })
        // With no report to rebuild them from, the lines are dropped, not kept.
        #expect(
            ClusterEnvironmentFileReport.recordable(transcript, environmentFile: nil)
                == ["bootstrap: materializing", "bootstrap: \(report.planSentence)",
                    "$ ssh example", "[envFile] KEEP"])
    }
}

/// The lines a site answers the read of its environment file with (nil: no
/// file there), for the test doubles that stand in for the SSH hop. It is the
/// read command's own format: the digest, the size, and the bytes as base64.
func environmentFileReadAnswer(_ text: String?, linkTarget: String? = nil) -> [String] {
    var lines: [String] = []
    if let linkTarget { lines += ["", "STEERLAB_ENV_FILE_LINK=\(linkTarget)"] }
    guard let text else { return lines + ["", "STEERLAB_ENV_FILE_STATE=absent"] }
    let data = Data(text.utf8)
    return lines + [
        "", "STEERLAB_ENV_FILE_STATE=present",
        "STEERLAB_ENV_FILE_SHA256=\(ClusterSupportPaths.sha256Hex(data))",
        "STEERLAB_ENV_FILE_BYTES=\(data.count)", "STEERLAB_ENV_FILE_BEGIN",
    ] + data.base64EncodedString(options: [.lineLength76Characters, .endLineWithLineFeed])
        .split(separator: "\n").map(String.init) + ["", "STEERLAB_ENV_FILE_END"]
}
