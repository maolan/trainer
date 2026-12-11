fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("freebsd") {
        println!("cargo:rerun-if-changed=src/oss.c");
        cc::Build::new().file("src/oss.c").compile("trainer_oss");
    }
}
