use super::*;
use crate::view::mcp::jobs::senna_parses;
use std::path::PathBuf;

#[test]
fn donor_deviation_runs_on_the_run_and_names_its_gene_table_first() {
    let a: DonorDeviationCall = parse(json!({
        "from": "r.senna.json",
        "flags": {"donor-of-batch": "donors.tsv", "device": "cuda"},
    }))
    .unwrap();
    let flags = flags::words("donor-deviation", &a.flags).unwrap();
    let t = donor_deviation_task(&a, &flags, "r.stage2");
    assert_eq!(
        t.argv,
        [
            "donor-deviation",
            "--from",
            "r.senna.json",
            "-o",
            "r.stage2",
            // recorded in the run wherever the output goes, so the view finds it
            "--record",
            "--donor-of-batch=donors.tsv",
            "--device=cuda"
        ]
    );
    senna_parses(&t.argv).unwrap();
    assert_eq!(
        t.made[0],
        (
            "donor_gene_deviation",
            PathBuf::from("r.stage2.donor_gene_deviation.parquet")
        )
    );
    assert_eq!(t.made.len(), 4);
    let bare: DonorDeviationCall = parse(json!({"from": "r"})).unwrap();
    assert_eq!(
        donor_deviation_task(&bare, &[], "s2").argv,
        ["donor-deviation", "--from", "r", "-o", "s2", "--record"]
    );
}
