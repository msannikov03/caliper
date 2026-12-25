//! How fast a camera's pictures become video here:
//! `encode_speed FOLDER_OF_JPEGS WIDTH HEIGHT`. A camera sends 30 a second.

use caliper_record::encode::encode;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [folder, width, height] = &args[..] else {
        return Err("encode_speed FOLDER_OF_JPEGS WIDTH HEIGHT".into());
    };
    let size = (width.parse()?, height.parse()?);
    let mut files: Vec<_> = std::fs::read_dir(folder)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    files.sort();
    let pictures: Vec<_> = files.iter().map(std::fs::read).collect::<Result<_, _>>()?;
    let out = std::env::temp_dir().join(format!("encode_speed-{}.mp4", std::process::id()));
    for threads in [1, 2, 4, 8] {
        let start = Instant::now();
        encode(pictures.iter().cloned().map(Ok), size, 30, &out, threads)?;
        println!(
            "{threads} threads: {:.0} pictures a second, {} kB",
            pictures.len() as f64 / start.elapsed().as_secs_f64(),
            std::fs::metadata(&out)?.len() / 1000
        );
        std::fs::remove_file(&out)?;
    }
    Ok(())
}
