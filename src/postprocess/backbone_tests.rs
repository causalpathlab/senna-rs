use super::*;

#[test]
fn diffusion_and_phate_take_a_backbone_by_default_the_rest_when_asked() {
    let none = BackboneArgs::default();
    assert_eq!(none.fraction("diffusion"), Some(DEFAULT_FRACTION));
    assert_eq!(none.fraction("phate"), Some(DEFAULT_FRACTION));
    assert_eq!(none.fraction("tsne"), None);
    assert_eq!(none.fraction("lle"), None);
    let asked = BackboneArgs {
        backbone: Some(0.1),
        no_backbone: false,
    };
    assert_eq!(asked.fraction("tsne"), Some(0.1));
    assert_eq!(asked.fraction("phate"), Some(0.1));
    let off = BackboneArgs {
        backbone: None,
        no_backbone: true,
    };
    assert_eq!(off.fraction("diffusion"), None);
    assert!(fraction("0").is_err() && fraction("1.5").is_err() && fraction("x").is_err());
    assert_eq!(fraction("1"), Ok(1.0));
}
