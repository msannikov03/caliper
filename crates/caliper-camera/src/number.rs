//! The number a virtual frame shows: a 7 x 5 grid of black and white cells in the top left corner.
//!
//! Four rows carry six bits each, highest first, and a seventh cell that makes the count of white
//! cells odd. The fifth row is always white, black, white, black, ... so that a black, a white or
//! an ordinary picture is not taken for a number. A cell is a fifteenth of the picture's shorter
//! side (32 pixels at 640x480), and only its middle is read, so the blur and the ringing of a lossy
//! codec at a cell's edge do no harm.

const COLUMNS: usize = 7;
const BIT_ROWS: usize = 4;
const BITS_PER_ROW: usize = 6;

/// Numbers wrap here: 24 bits, 6 days at 30 frames per second.
pub(crate) const WRAP: u32 = 1 << 24;

/// Below 4 pixels a cell has no middle worth reading.
fn cell_size(width: usize, height: usize) -> Option<usize> {
    let cell = width.min(height) / 15;
    (cell >= 4).then_some(cell)
}

fn cells(number: u32) -> [[bool; COLUMNS]; BIT_ROWS + 1] {
    let mut grid = [[false; COLUMNS]; BIT_ROWS + 1];
    for (r, row) in grid.iter_mut().take(BIT_ROWS).enumerate() {
        let mut white = 0;
        for (c, cell) in row.iter_mut().take(BITS_PER_ROW).enumerate() {
            *cell = number >> (23 - (r * BITS_PER_ROW + c)) & 1 == 1;
            white += usize::from(*cell);
        }
        row[BITS_PER_ROW] = white % 2 == 0;
    }
    for (c, cell) in grid[BIT_ROWS].iter_mut().enumerate() {
        *cell = c % 2 == 0;
    }
    grid
}

/// Draws `number` (modulo 2^24) over an RGB picture.
pub(crate) fn draw_number(rgb: &mut [u8], width: usize, height: usize, number: u32) {
    let Some(cell) = cell_size(width, height) else {
        return;
    };
    for (r, row) in cells(number % WRAP).iter().enumerate() {
        for y in r * cell..(r + 1) * cell {
            for (c, &white) in row.iter().enumerate() {
                let start = (y * width + c * cell) * 3;
                rgb[start..start + cell * 3].fill(if white { 255 } else { 0 });
            }
        }
    }
}

/// The number shown by a frame of a [`VirtualCamera`](crate::VirtualCamera), from its decoded
/// picture (8-bit RGB, row by row). It equals [`Image::seq`](crate::Image::seq) modulo 2^24.
///
/// `None` when the picture shows no number, or one too damaged to be sure of. The picture may have
/// been through JPEG and a video codec; it must not have been cropped or turned.
pub fn read_number(rgb: &[u8], width: u32, height: u32) -> Option<u32> {
    let (width, height) = (width as usize, height as usize);
    if rgb.len() != width.checked_mul(height)?.checked_mul(3)? {
        return None;
    }
    let cell = cell_size(width, height)?;
    let mut grid = [[false; COLUMNS]; BIT_ROWS + 1];
    for (r, row) in grid.iter_mut().enumerate() {
        for (c, white) in row.iter_mut().enumerate() {
            *white = match brightness(rgb, width, c * cell, r * cell, cell) {
                0..=95 => false,
                160.. => true,
                _ => return None,
            };
        }
    }
    let number = grid[..BIT_ROWS]
        .iter()
        .flat_map(|row| &row[..BITS_PER_ROW])
        .fold(0, |n, &white| n << 1 | u32::from(white));
    // Every parity cell and the fixed row at once.
    (grid == cells(number)).then_some(number)
}

/// Mean of the middle half of a cell, 0 to 255.
fn brightness(rgb: &[u8], width: usize, x0: usize, y0: usize, cell: usize) -> usize {
    let (from, to) = (cell / 4, cell - cell / 4);
    let sum: usize = (y0 + from..y0 + to)
        .flat_map(|y| &rgb[(y * width + x0 + from) * 3..(y * width + x0 + to) * 3])
        .map(|&v| usize::from(v))
        .sum();
    sum / ((to - from) * (to - from) * 3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_bit_is_drawn_and_read() {
        let (w, h) = (160, 120);
        let numbers = (0..24)
            .map(|b| 1 << b)
            .chain([0, 1, 12_345, 0xAAAAAA, WRAP - 1]);
        for n in numbers {
            let mut rgb = vec![90; w * h * 3];
            draw_number(&mut rgb, w, h, n);
            assert_eq!(read_number(&rgb, w as u32, h as u32), Some(n));
        }
    }

    #[test]
    fn a_picture_without_a_number_has_none() {
        let (w, h) = (640, 480);
        for shade in [0, 90, 128, 255] {
            assert_eq!(read_number(&vec![shade; w * h * 3], 640, 480), None);
        }
        // Wrong length, and too small for the cells.
        assert_eq!(read_number(&[0; 30], 640, 480), None);
        assert_eq!(read_number(&vec![0; 32 * 32 * 3], 32, 32), None);
    }

    #[test]
    fn one_flipped_cell_is_noticed_wherever_it_is() {
        let (w, h, cell) = (640, 480, 32);
        for r in 0..BIT_ROWS + 1 {
            for c in 0..COLUMNS {
                let mut rgb = vec![90; w * h * 3];
                draw_number(&mut rgb, w, h, 0x5A5A5A);
                for y in r * cell..(r + 1) * cell {
                    for v in &mut rgb[(y * w + c * cell) * 3..(y * w + (c + 1) * cell) * 3] {
                        *v = 255 - *v;
                    }
                }
                assert_eq!(read_number(&rgb, 640, 480), None, "cell {r},{c}");
            }
        }
    }
}
