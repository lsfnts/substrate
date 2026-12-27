//! Pure-Rust ZIP archive reader and writer (`ZipArchive`, `ZipWriter`) powered by `substrate-zlib`.
//!
//! Drop-in replacement for the `zip` crate covering Stored and Deflated entries, ZIP32 & ZIP64,
//! UTF-8 entry names, CRC-32 verification, and Unix symlink mode detection.

use std::borrow::Cow;
use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};

const SIG_LFH: u32 = 0x0403_4B50;
const SIG_CDH: u32 = 0x0201_4B50;
const SIG_EOCD: u32 = 0x0605_4B50;
const SIG_ZIP64_EOCD: u32 = 0x0606_4B50;
const SIG_ZIP64_LOC: u32 = 0x0706_4B50;

pub mod result {
    pub use super::{ZipError, ZipResult};
}

pub mod write {
    pub use super::{SimpleFileOptions, ZipWriter};
}

substrate_error::define_error! {
    pub enum ZipError {
        #[from] #[msg("I/O error: {0}")]
        Io(io::Error),
        #[msg("invalid Zip archive: {0}")]
        InvalidArchive(Cow<'static, str>),
        #[msg("unsupported Zip archive: {0}")]
        UnsupportedArchive(Cow<'static, str>),
        #[msg("specified file not found in archive")]
        FileNotFound,
    }
}

pub type ZipResult<T> = std::result::Result<T, ZipError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionMethod {
    Stored,
    Deflated,
}

#[derive(Debug, Clone, Copy)]
pub struct SimpleFileOptions {
    method: CompressionMethod,
    unix_permissions: Option<u32>,
}

impl Default for SimpleFileOptions {
    fn default() -> Self {
        Self { method: CompressionMethod::Deflated, unix_permissions: None }
    }
}

impl SimpleFileOptions {
    pub fn compression_method(mut self, method: CompressionMethod) -> Self {
        self.method = method;
        self
    }

    pub fn unix_permissions(mut self, mode: u32) -> Self {
        self.unix_permissions = Some(mode);
        self
    }
}

#[derive(Debug, Clone)]
struct EntryMeta {
    name_raw: Vec<u8>,
    method: u16,
    crc32: u32,
    comp_size: u64,
    uncomp_size: u64,
    local_header_offset: u64,
    external_attr: u32,
    made_by: u16,
}

impl EntryMeta {
    fn name_str(&self) -> ZipResult<&str> {
        std::str::from_utf8(&self.name_raw)
            .map_err(|_| ZipError::InvalidArchive(Cow::Borrowed("entry name is not valid UTF-8")))
    }

    fn is_dir(&self) -> bool {
        self.name_raw.ends_with(b"/") || self.name_raw.ends_with(b"\\")
    }

    fn is_symlink(&self) -> bool {
        let host_os = self.made_by >> 8;
        if host_os == 3 {
            let mode = self.external_attr >> 16;
            (mode & 0o170000) == 0o120000
        } else {
            false
        }
    }
}

pub struct ZipArchive<R> {
    reader: R,
    entries: Vec<EntryMeta>,
}

impl<R: Read + Seek> ZipArchive<R> {
    pub fn new(mut reader: R) -> ZipResult<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        if file_len < 22 {
            return Err(ZipError::InvalidArchive(Cow::Borrowed("file too small to be a ZIP")));
        }

        // Search backwards up to 65557 bytes for EOCD signature.
        let search_len = file_len.min(65535 + 22) as usize;
        let search_start = file_len - search_len as u64;
        reader.seek(SeekFrom::Start(search_start))?;
        let mut tail = vec![0u8; search_len];
        reader.read_exact(&mut tail)?;

        let eocd_rel = (0..=search_len - 22)
            .rev()
            .find(|&i| u32::from_le_bytes(tail[i..i + 4].try_into().unwrap()) == SIG_EOCD)
            .ok_or_else(|| {
                ZipError::InvalidArchive(Cow::Borrowed("could not find central directory end"))
            })?;
        let eocd = &tail[eocd_rel..];
        let mut cd_entries = u16::from_le_bytes(eocd[10..12].try_into().unwrap()) as u64;
        let mut cd_size = u32::from_le_bytes(eocd[12..16].try_into().unwrap()) as u64;
        let mut cd_offset = u32::from_le_bytes(eocd[16..20].try_into().unwrap()) as u64;

        // Check for ZIP64 EOCD locator right before EOCD.
        if eocd_rel >= 20 {
            let loc = &tail[eocd_rel - 20..eocd_rel];
            if u32::from_le_bytes(loc[0..4].try_into().unwrap()) == SIG_ZIP64_LOC {
                let z64_off = u64::from_le_bytes(loc[8..16].try_into().unwrap());
                if z64_off + 56 <= file_len {
                    reader.seek(SeekFrom::Start(z64_off))?;
                    let mut z64 = [0u8; 56];
                    reader.read_exact(&mut z64)?;
                    if u32::from_le_bytes(z64[0..4].try_into().unwrap()) == SIG_ZIP64_EOCD {
                        cd_entries = u64::from_le_bytes(z64[32..40].try_into().unwrap());
                        cd_size = u64::from_le_bytes(z64[40..48].try_into().unwrap());
                        cd_offset = u64::from_le_bytes(z64[48..56].try_into().unwrap());
                    }
                }
            }
        }

        if cd_offset.saturating_add(cd_size) > file_len {
            return Err(ZipError::InvalidArchive(Cow::Borrowed(
                "central directory extends past end of file",
            )));
        }

        reader.seek(SeekFrom::Start(cd_offset))?;
        let mut cd_buf = vec![0u8; cd_size as usize];
        reader.read_exact(&mut cd_buf)?;

        let mut entries = Vec::with_capacity((cd_entries as usize).min(100_000));
        let mut pos = 0usize;
        while pos + 46 <= cd_buf.len() {
            let sig = u32::from_le_bytes(cd_buf[pos..pos + 4].try_into().unwrap());
            if sig != SIG_CDH {
                break;
            }
            let made_by = u16::from_le_bytes(cd_buf[pos + 4..pos + 6].try_into().unwrap());
            let method = u16::from_le_bytes(cd_buf[pos + 10..pos + 12].try_into().unwrap());
            let crc32 = u32::from_le_bytes(cd_buf[pos + 16..pos + 20].try_into().unwrap());
            let mut comp_size =
                u32::from_le_bytes(cd_buf[pos + 20..pos + 24].try_into().unwrap()) as u64;
            let mut uncomp_size =
                u32::from_le_bytes(cd_buf[pos + 24..pos + 28].try_into().unwrap()) as u64;
            let name_len = u16::from_le_bytes(cd_buf[pos + 28..pos + 30].try_into().unwrap()) as usize;
            let extra_len = u16::from_le_bytes(cd_buf[pos + 30..pos + 32].try_into().unwrap()) as usize;
            let comment_len =
                u16::from_le_bytes(cd_buf[pos + 32..pos + 34].try_into().unwrap()) as usize;
            let external_attr = u32::from_le_bytes(cd_buf[pos + 38..pos + 42].try_into().unwrap());
            let mut local_header_offset =
                u32::from_le_bytes(cd_buf[pos + 42..pos + 46].try_into().unwrap()) as u64;

            let name_start = pos + 46;
            let extra_start = name_start + name_len;
            let next_pos = extra_start + extra_len + comment_len;
            if next_pos > cd_buf.len() {
                return Err(ZipError::InvalidArchive(Cow::Borrowed(
                    "truncated central directory entry",
                )));
            }
            let name_raw = cd_buf[name_start..extra_start].to_vec();
            let extra = &cd_buf[extra_start..extra_start + extra_len];

            // Parse ZIP64 extra field (header ID 0x0001) if any 32-bit field is saturated.
            if uncomp_size == 0xFFFF_FFFF
                || comp_size == 0xFFFF_FFFF
                || local_header_offset == 0xFFFF_FFFF
            {
                let mut ep = 0usize;
                while ep + 4 <= extra.len() {
                    let id = u16::from_le_bytes(extra[ep..ep + 2].try_into().unwrap());
                    let sz = u16::from_le_bytes(extra[ep + 2..ep + 4].try_into().unwrap()) as usize;
                    ep += 4;
                    if ep + sz > extra.len() {
                        break;
                    }
                    if id == 0x0001 {
                        let mut zp = ep;
                        if uncomp_size == 0xFFFF_FFFF && zp + 8 <= ep + sz {
                            uncomp_size = u64::from_le_bytes(extra[zp..zp + 8].try_into().unwrap());
                            zp += 8;
                        }
                        if comp_size == 0xFFFF_FFFF && zp + 8 <= ep + sz {
                            comp_size = u64::from_le_bytes(extra[zp..zp + 8].try_into().unwrap());
                            zp += 8;
                        }
                        if local_header_offset == 0xFFFF_FFFF && zp + 8 <= ep + sz {
                            local_header_offset =
                                u64::from_le_bytes(extra[zp..zp + 8].try_into().unwrap());
                        }
                        break;
                    }
                    ep += sz;
                }
            }

            entries.push(EntryMeta {
                name_raw,
                method,
                crc32,
                comp_size,
                uncomp_size,
                local_header_offset,
                external_attr,
                made_by,
            });
            pos = next_pos;
        }

        Ok(Self { reader, entries })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn name_for_index(&self, index: usize) -> Option<ZipResult<&str>> {
        self.entries.get(index).map(EntryMeta::name_str)
    }

    pub fn by_index_raw(&mut self, index: usize) -> ZipResult<ZipEntryRaw<'_>> {
        let meta = self.entries.get(index).ok_or(ZipError::FileNotFound)?;
        Ok(ZipEntryRaw { meta })
    }

    pub fn by_index(&mut self, index: usize) -> ZipResult<ZipFile> {
        let meta = self.entries.get(index).ok_or(ZipError::FileNotFound)?.clone();
        self.reader.seek(SeekFrom::Start(meta.local_header_offset))?;
        let mut lfh = [0u8; 30];
        self.reader.read_exact(&mut lfh)?;
        if u32::from_le_bytes(lfh[0..4].try_into().unwrap()) != SIG_LFH {
            return Err(ZipError::InvalidArchive(Cow::Borrowed("invalid local file header")));
        }
        let name_len = u16::from_le_bytes(lfh[26..28].try_into().unwrap()) as u64;
        let extra_len = u16::from_le_bytes(lfh[28..30].try_into().unwrap()) as u64;
        self.reader.seek(SeekFrom::Current((name_len + extra_len) as i64))?;

        let mut comp = vec![0u8; meta.comp_size as usize];
        self.reader.read_exact(&mut comp)?;

        let data = match meta.method {
            0 => comp,
            8 => crate::inflate_raw(&comp)
                .map_err(|e| ZipError::InvalidArchive(Cow::Owned(e.to_string())))?,
            m => {
                return Err(ZipError::UnsupportedArchive(Cow::Owned(format!(
                    "compression method {m} is not supported"
                ))));
            }
        };
        let actual_crc = crate::crc32(&data);
        if actual_crc != meta.crc32 {
            return Err(ZipError::InvalidArchive(Cow::Owned(format!(
                "CRC-32 mismatch: expected 0x{:08x}, got 0x{actual_crc:08x}",
                meta.crc32
            ))));
        }
        Ok(ZipFile { size: meta.uncomp_size, cursor: Cursor::new(data) })
    }
}

pub struct ZipEntryRaw<'a> {
    meta: &'a EntryMeta,
}

impl<'a> ZipEntryRaw<'a> {
    pub fn name(&self) -> ZipResult<Cow<'a, str>> {
        self.meta.name_str().map(Cow::Borrowed)
    }

    pub fn size(&self) -> u64 {
        self.meta.uncomp_size
    }

    pub fn is_dir(&self) -> bool {
        self.meta.is_dir()
    }

    pub fn is_symlink(&self) -> bool {
        self.meta.is_symlink()
    }
}

pub struct ZipFile {
    size: u64,
    cursor: Cursor<Vec<u8>>,
}

impl ZipFile {
    pub fn size(&self) -> u64 {
        self.size
    }
}

impl Read for ZipFile {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.cursor.read(buf)
    }
}

struct WrittenEntry {
    name: Vec<u8>,
    method: u16,
    crc32: u32,
    comp_size: u32,
    uncomp_size: u32,
    local_offset: u32,
    external_attr: u32,
    made_by: u16,
}

struct PendingEntry {
    name: Vec<u8>,
    options: SimpleFileOptions,
    data: Vec<u8>,
}

pub struct ZipWriter<W: Write + Seek> {
    writer: W,
    written: Vec<WrittenEntry>,
    current: Option<PendingEntry>,
}

impl<W: Write + Seek> ZipWriter<W> {
    pub fn new(writer: W) -> Self {
        Self { writer, written: Vec::new(), current: None }
    }

    fn flush_current(&mut self) -> ZipResult<()> {
        let Some(cur) = self.current.take() else {
            return Ok(());
        };
        let local_offset = self.writer.stream_position()? as u32;
        let crc = crate::crc32(&cur.data);
        let uncomp_size = cur.data.len() as u32;
        let (method, payload) = match cur.options.method {
            CompressionMethod::Stored => (0u16, cur.data),
            CompressionMethod::Deflated => (8u16, crate::deflate_raw(&cur.data)),
        };
        let comp_size = payload.len() as u32;
        let flags: u16 = 1 << 11; // UTF-8 filename flag

        // Local file header
        self.writer.write_all(&SIG_LFH.to_le_bytes())?;
        self.writer.write_all(&20u16.to_le_bytes())?; // version needed
        self.writer.write_all(&flags.to_le_bytes())?;
        self.writer.write_all(&method.to_le_bytes())?;
        self.writer.write_all(&0u16.to_le_bytes())?; // mod time
        self.writer.write_all(&0u16.to_le_bytes())?; // mod date
        self.writer.write_all(&crc.to_le_bytes())?;
        self.writer.write_all(&comp_size.to_le_bytes())?;
        self.writer.write_all(&uncomp_size.to_le_bytes())?;
        self.writer.write_all(&(cur.name.len() as u16).to_le_bytes())?;
        self.writer.write_all(&0u16.to_le_bytes())?; // extra len
        self.writer.write_all(&cur.name)?;
        self.writer.write_all(&payload)?;

        let (made_by, external_attr) = match cur.options.unix_permissions {
            Some(mode) => ((3u16 << 8) | 20, mode << 16),
            None => (20u16, 0u32),
        };
        self.written.push(WrittenEntry {
            name: cur.name,
            method,
            crc32: crc,
            comp_size,
            uncomp_size,
            local_offset,
            external_attr,
            made_by,
        });
        Ok(())
    }

    pub fn start_file<S: Into<String>>(
        &mut self,
        name: S,
        options: SimpleFileOptions,
    ) -> ZipResult<()> {
        self.flush_current()?;
        self.current =
            Some(PendingEntry { name: name.into().into_bytes(), options, data: Vec::new() });
        Ok(())
    }

    pub fn add_directory<S: Into<String>>(
        &mut self,
        name: S,
        options: SimpleFileOptions,
    ) -> ZipResult<()> {
        let mut s = name.into();
        if !s.ends_with('/') {
            s.push('/');
        }
        self.start_file(s, options.compression_method(CompressionMethod::Stored))?;
        self.flush_current()
    }

    pub fn finish(mut self) -> ZipResult<W> {
        self.flush_current()?;
        let cd_offset = self.writer.stream_position()? as u32;
        let flags: u16 = 1 << 11;
        for e in &self.written {
            self.writer.write_all(&SIG_CDH.to_le_bytes())?;
            self.writer.write_all(&e.made_by.to_le_bytes())?;
            self.writer.write_all(&20u16.to_le_bytes())?;
            self.writer.write_all(&flags.to_le_bytes())?;
            self.writer.write_all(&e.method.to_le_bytes())?;
            self.writer.write_all(&0u16.to_le_bytes())?;
            self.writer.write_all(&0u16.to_le_bytes())?;
            self.writer.write_all(&e.crc32.to_le_bytes())?;
            self.writer.write_all(&e.comp_size.to_le_bytes())?;
            self.writer.write_all(&e.uncomp_size.to_le_bytes())?;
            self.writer.write_all(&(e.name.len() as u16).to_le_bytes())?;
            self.writer.write_all(&0u16.to_le_bytes())?; // extra len
            self.writer.write_all(&0u16.to_le_bytes())?; // comment len
            self.writer.write_all(&0u16.to_le_bytes())?; // disk start
            self.writer.write_all(&0u16.to_le_bytes())?; // internal attr
            self.writer.write_all(&e.external_attr.to_le_bytes())?;
            self.writer.write_all(&e.local_offset.to_le_bytes())?;
            self.writer.write_all(&e.name)?;
        }
        let cd_end = self.writer.stream_position()? as u32;
        let cd_size = cd_end - cd_offset;
        let count = self.written.len() as u16;

        self.writer.write_all(&SIG_EOCD.to_le_bytes())?;
        self.writer.write_all(&0u16.to_le_bytes())?;
        self.writer.write_all(&0u16.to_le_bytes())?;
        self.writer.write_all(&count.to_le_bytes())?;
        self.writer.write_all(&count.to_le_bytes())?;
        self.writer.write_all(&cd_size.to_le_bytes())?;
        self.writer.write_all(&cd_offset.to_le_bytes())?;
        self.writer.write_all(&0u16.to_le_bytes())?;
        self.writer.flush()?;
        Ok(self.writer)
    }
}

impl<W: Write + Seek> Write for ZipWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let Some(cur) = self.current.as_mut() else {
            return Err(io::Error::other("ZipWriter::write called without start_file"));
        };
        cur.data.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zip_roundtrip_stored_and_deflated() {
        let mut w = ZipWriter::new(Cursor::new(Vec::new()));
        w.add_directory("app/", SimpleFileOptions::default()).unwrap();
        w.start_file("app/hello.txt", SimpleFileOptions::default()).unwrap();
        w.write_all(b"hello world! ".repeat(100).as_slice()).unwrap();
        w.start_file(
            "app/raw.bin",
            SimpleFileOptions::default().compression_method(CompressionMethod::Stored),
        )
        .unwrap();
        w.write_all(b"\x00\x01\x02\x03").unwrap();
        let bytes = w.finish().unwrap().into_inner();

        let mut arc = ZipArchive::new(Cursor::new(bytes)).unwrap();
        assert_eq!(arc.len(), 3);
        assert!(arc.by_index_raw(0).unwrap().is_dir());
        assert_eq!(arc.name_for_index(1).unwrap().unwrap(), "app/hello.txt");
        let mut f1 = arc.by_index(1).unwrap();
        let mut s = Vec::new();
        f1.read_to_end(&mut s).unwrap();
        assert_eq!(s, b"hello world! ".repeat(100));
        let mut f2 = arc.by_index(2).unwrap();
        let mut b = Vec::new();
        f2.read_to_end(&mut b).unwrap();
        assert_eq!(b, b"\x00\x01\x02\x03");
    }
}
