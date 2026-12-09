import ExperimentKit
import SwiftUI

/// The review of a held merge, before anything is sent.
///
/// A split run whose shards did not all run under one environment stops with
/// its shards kept, and the engine waits for the researcher. This sheet says
/// what differs and which conditions each shard ran, in the engine's own
/// account, and that results made under different software or hardware can
/// differ in their numbers. "Accept and Merge" is the acceptance; Cancel
/// sends nothing. The words are `HeldMergeText`'s, where the tests reach them.
struct MergeReviewSheet: View {
    let jobID: String
    let held: HeldShardMerge
    /// Sends the acceptance. Called at most once, after the sheet closes.
    let accept: () -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(HeldMergeText.reviewTitle(jobID: jobID))
                .font(.title2)
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    ForEach(
                        Array(HeldMergeText.reviewParagraphs(held: held).enumerated()),
                        id: \.offset
                    ) { _, paragraph in
                        Text(paragraph)
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }
                    .keyboardShortcut(.cancelAction)
                    .help("close this review — nothing is sent, and the shards stay kept")
                // Not the default button: Return must not accept a
                // difference between conditions on the researcher's behalf.
                Button(HeldMergeText.acceptLabel) {
                    dismiss()
                    accept()
                }
                .help("accept the difference and ask the engine to merge the kept "
                    + "shards — the run and its methods record what differed and "
                    + "your acceptance")
            }
        }
        .padding()
        .frame(minWidth: 560, idealWidth: 640, minHeight: 380, idealHeight: 440)
    }
}
