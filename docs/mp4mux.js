/**
 * mp4mux.js — Zero-dependency ISO-BMFF (.mp4) muxer for Beluga WebCodecs Video Export
 *
 * Supports:
 *   - Video: H.264 ('avc1' with avcC + Annex-B auto-conversion) and VP9 ('vp09' with vpcC)
 *   - Audio: AAC-LC ('mp4a' with esds) and Opus ('Opus' with dOps)
 * Outputs +faststart MP4 (ftyp + moov + mdat) ready for web, mobile, VLC, and desktop players.
 */

(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.BelugaMP4Muxer = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function concatU8(arrays) {
    let total = 0;
    for (let i = 0; i < arrays.length; i++) total += arrays[i].byteLength;
    const out = new Uint8Array(total);
    let off = 0;
    for (let i = 0; i < arrays.length; i++) {
      out.set(arrays[i], off);
      off += arrays[i].byteLength;
    }
    return out;
  }

  function asciiBytes(str) {
    const out = new Uint8Array(str.length);
    for (let i = 0; i < str.length; i++) out[i] = str.charCodeAt(i) & 0xff;
    return out;
  }

  function u32be(v) {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v >>> 0, false);
    return b;
  }

  function box(type, ...parts) {
    const payload = concatU8(parts);
    const hdr = new Uint8Array(8);
    new DataView(hdr.buffer).setUint32(0, 8 + payload.byteLength, false);
    for (let i = 0; i < 4; i++) hdr[4 + i] = type.charCodeAt(i);
    return concatU8([hdr, payload]);
  }

  function fullBox(type, version, flags, ...parts) {
    const vf = new Uint8Array(4);
    vf[0] = version & 0xff;
    vf[1] = (flags >> 16) & 0xff;
    vf[2] = (flags >> 8) & 0xff;
    vf[3] = flags & 0xff;
    return box(type, vf, ...parts);
  }

  // ---- Annex-B H.264 helper (in case a browser outputs start-code NALUs instead of AVCC) ----
  function isAnnexB(data) {
    return (
      (data.byteLength >= 4 && data[0] === 0 && data[1] === 0 && data[2] === 0 && data[3] === 1) ||
      (data.byteLength >= 3 && data[0] === 0 && data[1] === 0 && data[2] === 1)
    );
  }

  function splitAnnexBNalus(data) {
    const nalus = [];
    let i = 0;
    const n = data.byteLength;
    const findStart = (pos) => {
      for (let k = pos; k < n - 2; k++) {
        if (data[k] === 0 && data[k + 1] === 0) {
          if (data[k + 2] === 1) return [k, 3];
          if (k + 3 < n && data[k + 2] === 0 && data[k + 3] === 1) return [k, 4];
        }
      }
      return [-1, 0];
    };
    let [start, scLen] = findStart(0);
    while (start >= 0) {
      const bodyStart = start + scLen;
      const [nextStart, nextLen] = findStart(bodyStart);
      const bodyEnd = nextStart >= 0 ? nextStart : n;
      if (bodyEnd > bodyStart) nalus.push(data.subarray(bodyStart, bodyEnd));
      start = nextStart;
      scLen = nextLen;
      i = bodyEnd;
    }
    return nalus;
  }

  function annexBToAvccSampleAndConfig(data) {
    const nalus = splitAnnexBNalus(data);
    let sps = null;
    let pps = null;
    const outParts = [];
    for (const nalu of nalus) {
      const ntype = nalu[0] & 0x1f;
      if (ntype === 7 && !sps) sps = nalu;
      else if (ntype === 8 && !pps) pps = nalu;
      else if (ntype !== 9) {
        outParts.push(u32be(nalu.byteLength), nalu);
      }
    }
    let avcC = null;
    if (sps && pps && sps.byteLength >= 4) {
      avcC = new Uint8Array(11 + sps.byteLength + pps.byteLength);
      let p = 0;
      avcC[p++] = 1;           // configurationVersion
      avcC[p++] = sps[1];      // AVCProfileIndication
      avcC[p++] = sps[2];      // profile_compatibility
      avcC[p++] = sps[3];      // AVCLevelIndication
      avcC[p++] = 0xff;        // lengthSizeMinusOne = 3 (4-byte lengths)
      avcC[p++] = 0xe1;        // numOfSequenceParameterSets = 1
      avcC[p++] = (sps.byteLength >> 8) & 0xff;
      avcC[p++] = sps.byteLength & 0xff;
      avcC.set(sps, p); p += sps.byteLength;
      avcC[p++] = 1;           // numOfPictureParameterSets = 1
      avcC[p++] = (pps.byteLength >> 8) & 0xff;
      avcC[p++] = pps.byteLength & 0xff;
      avcC.set(pps, p);
    }
    return { sample: concatU8(outParts), avcC };
  }

  // ---- AudioSpecificConfig for AAC-LC (2 bytes) ----
  const AAC_FREQ_TABLE = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
  function buildAacSpecificConfig(sr, channels) {
    let freqIdx = AAC_FREQ_TABLE.indexOf(sr);
    if (freqIdx < 0) freqIdx = 3; // 48000 fallback
    const objType = 2; // AAC-LC
    const b0 = ((objType & 0x1f) << 3) | ((freqIdx >> 1) & 0x07);
    const b1 = ((freqIdx & 0x01) << 7) | ((channels & 0x0f) << 3);
    return new Uint8Array([b0, b1]);
  }

  function buildEsdsBox(ascBytes, bitrate = 192000) {
    const asc = ascBytes && ascBytes.byteLength >= 2 ? ascBytes : buildAacSpecificConfig(48000, 2);
    // DecoderSpecificInfo (tag 0x05)
    const dsi = concatU8([new Uint8Array([0x05, asc.byteLength]), asc]);
    // DecoderConfigDescriptor (tag 0x04)
    const dcdBody = new Uint8Array(13);
    const dv = new DataView(dcdBody.buffer);
    dcdBody[0] = 0x40; // MPEG-4 Audio
    dcdBody[1] = 0x15; // streamType = audio (5 << 2 | 1)
    // bufferSizeDB = 0 (3 bytes)
    dv.setUint32(5, bitrate >>> 0, false); // maxBitrate
    dv.setUint32(9, bitrate >>> 0, false); // avgBitrate
    const dcdContent = concatU8([dcdBody, dsi]);
    const dcd = concatU8([new Uint8Array([0x04, dcdContent.byteLength]), dcdContent]);
    // SLConfigDescriptor (tag 0x06)
    const sl = new Uint8Array([0x06, 0x01, 0x02]);
    // ES_Descriptor (tag 0x03)
    const esContent = concatU8([new Uint8Array([0x00, 0x02, 0x00]), dcd, sl]);
    const es = concatU8([new Uint8Array([0x03, esContent.byteLength]), esContent]);
    return fullBox("esds", 0, 0, es);
  }

  function buildDOpsBox(sr, channels, description) {
    // Parse preSkip from OpusHead if provided (bytes 10..11 LE), else default 312
    let preSkip = 312;
    let outGain = 0;
    if (description && description.byteLength >= 18) {
      const u = new Uint8Array(description.buffer || description, description.byteOffset || 0, description.byteLength);
      if (u[0] === 0x4f && u[1] === 0x70 && u[2] === 0x75 && u[3] === 0x73) { // "Opus"
        const dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
        preSkip = dv.getUint16(10, true);
        outGain = dv.getInt16(16, true);
      }
    }
    const payload = new Uint8Array(11);
    const dv = new DataView(payload.buffer);
    payload[0] = 0; // Version
    payload[1] = channels & 0xff;
    dv.setUint16(2, preSkip, false);
    dv.setUint32(4, sr >>> 0, false);
    dv.setInt16(8, outGain, false);
    payload[10] = 0; // ChannelMappingFamily = 0 (mono/stereo)
    return box("dOps", payload);
  }

  function buildVpcCBox(description) {
    // Standard VP9 profile 0, level 3.1, 8-bit 4:2:0, BT.709
    if (description && description.byteLength >= 8) {
      const u = new Uint8Array(description.buffer || description, description.byteOffset || 0, description.byteLength);
      return fullBox("vpcC", 1, 0, u);
    }
    const payload = new Uint8Array([
      0x00, // profile = 0
      0x1f, // level = 31 (3.1)
      0x82, // bitDepth=8 (0x80) | chromaSubsampling=1 (0x02) | videoFullRange=0
      0x01, // colourPrimaries = BT.709
      0x01, // transferCharacteristics = BT.709
      0x01, // matrixCoefficients = BT.709
      0x00, 0x00, // codecIntializationDataSize = 0
    ]);
    return fullBox("vpcC", 1, 0, payload);
  }

  class MP4Muxer {
    constructor(opts) {
      this.width = opts.width;
      this.height = opts.height;
      this.fps = opts.fps || 30;
      this.videoCodec = opts.videoCodec || "avc1"; // "avc1" | "vp09"
      this.audioCodec = opts.audioCodec || "mp4a"; // "mp4a" | "Opus" | null
      this.audioSampleRate = opts.audioSampleRate || 48000;
      this.audioChannels = opts.audioChannels || 2;
      this.videoDescription = null;
      this.audioDescription = null;
      this.videoSamples = []; // { data: Uint8Array, tsUs: number, durUs: number, key: boolean }
      this.audioSamples = []; // { data: Uint8Array, tsUs: number, durUs: number }
    }

    addVideoChunk(dataU8, tsUs, durUs, isKey, description) {
      let bytes = dataU8 instanceof Uint8Array ? dataU8 : new Uint8Array(dataU8);
      if (description && !this.videoDescription) {
        this.videoDescription = new Uint8Array(description.buffer || description, description.byteOffset || 0, description.byteLength).slice();
      }
      if (this.videoCodec === "avc1" && isAnnexB(bytes)) {
        const conv = annexBToAvccSampleAndConfig(bytes);
        if (conv.avcC && !this.videoDescription) this.videoDescription = conv.avcC;
        bytes = conv.sample;
      }
      if (bytes.byteLength === 0) return;
      this.videoSamples.push({ data: bytes, tsUs: Math.max(0, tsUs), durUs: Math.max(0, durUs || 0), key: !!isKey });
    }

    addAudioChunk(dataU8, tsUs, durUs, description) {
      const bytes = dataU8 instanceof Uint8Array ? dataU8 : new Uint8Array(dataU8);
      if (description && !this.audioDescription) {
        this.audioDescription = new Uint8Array(description.buffer || description, description.byteOffset || 0, description.byteLength).slice();
      }
      if (bytes.byteLength === 0) return;
      this.audioSamples.push({ data: bytes, tsUs: Math.max(0, tsUs), durUs: Math.max(0, durUs || 0) });
    }

    _buildStts(durations) {
      // Run-length encode sample durations
      const entries = [];
      for (let i = 0; i < durations.length; i++) {
        const d = Math.max(1, Math.round(durations[i]));
        if (entries.length > 0 && entries[entries.length - 1][1] === d) {
          entries[entries.length - 1][0]++;
        } else {
          entries.push([1, d]);
        }
      }
      const buf = new Uint8Array(4 + entries.length * 8);
      const dv = new DataView(buf.buffer);
      dv.setUint32(0, entries.length, false);
      for (let i = 0; i < entries.length; i++) {
        dv.setUint32(4 + i * 8, entries[i][0], false);
        dv.setUint32(8 + i * 8, entries[i][1], false);
      }
      return fullBox("stts", 0, 0, buf);
    }

    _buildStsc() {
      const buf = new Uint8Array(16);
      const dv = new DataView(buf.buffer);
      dv.setUint32(0, 1, false); // entry_count = 1
      dv.setUint32(4, 1, false); // first_chunk = 1
      dv.setUint32(8, 1, false); // samples_per_chunk = 1
      dv.setUint32(12, 1, false); // sample_description_index = 1
      return fullBox("stsc", 0, 0, buf);
    }

    _buildStsz(samples) {
      const buf = new Uint8Array(8 + samples.length * 4);
      const dv = new DataView(buf.buffer);
      dv.setUint32(0, 0, false); // variable sample size
      dv.setUint32(4, samples.length, false);
      for (let i = 0; i < samples.length; i++) {
        dv.setUint32(8 + i * 4, samples[i].data.byteLength, false);
      }
      return fullBox("stsz", 0, 0, buf);
    }

    _buildStco(offsets) {
      const buf = new Uint8Array(4 + offsets.length * 4);
      const dv = new DataView(buf.buffer);
      dv.setUint32(0, offsets.length, false);
      for (let i = 0; i < offsets.length; i++) {
        dv.setUint32(4 + i * 4, offsets[i] >>> 0, false);
      }
      return fullBox("stco", 0, 0, buf);
    }

    _buildStss(samples) {
      const keys = [];
      for (let i = 0; i < samples.length; i++) {
        if (samples[i].key) keys.push(i + 1);
      }
      if (keys.length === 0) keys.push(1);
      const buf = new Uint8Array(4 + keys.length * 4);
      const dv = new DataView(buf.buffer);
      dv.setUint32(0, keys.length, false);
      for (let i = 0; i < keys.length; i++) dv.setUint32(4 + i * 4, keys[i], false);
      return fullBox("stss", 0, 0, buf);
    }

    _buildTkhd(trackId, durMovieMs, isVideo) {
      const b = new Uint8Array(80);
      const dv = new DataView(b.buffer);
      dv.setUint32(8, trackId, false);
      dv.setUint32(16, durMovieMs >>> 0, false);
      if (!isVideo) dv.setUint16(32, 0x0100, false); // audio volume 1.0
      // Identity unity matrix
      dv.setUint32(36, 0x00010000, false);
      dv.setUint32(52, 0x00010000, false);
      dv.setUint32(68, 0x40000000, false);
      if (isVideo) {
        dv.setUint32(72, (this.width << 16) >>> 0, false);
        dv.setUint32(76, (this.height << 16) >>> 0, false);
      }
      return fullBox("tkhd", 0, 3, b);
    }

    _buildMdhd(timescale, durTicks) {
      const b = new Uint8Array(20);
      const dv = new DataView(b.buffer);
      dv.setUint32(8, timescale >>> 0, false);
      dv.setUint32(12, durTicks >>> 0, false);
      dv.setUint16(16, 0x55c4, false); // language = 'und'
      return fullBox("mdhd", 0, 0, b);
    }

    _buildHdlr(kind, name) {
      const b = new Uint8Array(20);
      for (let i = 0; i < 4; i++) b[4 + i] = kind.charCodeAt(i);
      return fullBox("hdlr", 0, 0, b, asciiBytes(name + "\0"));
    }

    _buildDinf() {
      const url = fullBox("url ", 0, 1);
      const dref = fullBox("dref", 0, 0, u32be(1), url);
      return box("dinf", dref);
    }

    _buildVideoStsd() {
      const entry = new Uint8Array(78);
      const dv = new DataView(entry.buffer);
      dv.setUint16(6, 1, false); // data_reference_index
      dv.setUint16(24, this.width, false);
      dv.setUint16(26, this.height, false);
      dv.setUint32(28, 0x00480000, false); // 72 dpi horiz
      dv.setUint32(32, 0x00480000, false); // 72 dpi vert
      dv.setUint16(40, 1, false); // frame_count
      dv.setUint16(74, 0x0018, false); // depth = 24
      dv.setInt16(76, -1, false); // pre_defined

      let cfgBox;
      if (this.videoCodec === "vp09") {
        cfgBox = buildVpcCBox(this.videoDescription);
      } else {
        if (!this.videoDescription) {
          throw new Error("Missing H.264 avcC decoder description.");
        }
        cfgBox = box("avcC", this.videoDescription);
      }
      const sampleEntry = box(this.videoCodec, entry, cfgBox);
      return fullBox("stsd", 0, 0, u32be(1), sampleEntry);
    }

    _buildAudioStsd() {
      const entry = new Uint8Array(28);
      const dv = new DataView(entry.buffer);
      dv.setUint16(6, 1, false); // data_reference_index
      dv.setUint16(16, this.audioChannels, false);
      dv.setUint16(18, 16, false); // sampleSize = 16
      const srField = this.audioCodec === "Opus" ? 48000 : this.audioSampleRate;
      dv.setUint32(24, (srField << 16) >>> 0, false);

      const cfgBox = this.audioCodec === "Opus"
        ? buildDOpsBox(this.audioSampleRate, this.audioChannels, this.audioDescription)
        : buildEsdsBox(this.audioDescription || buildAacSpecificConfig(this.audioSampleRate, this.audioChannels));
      const sampleEntry = box(this.audioCodec, entry, cfgBox);
      return fullBox("stsd", 0, 0, u32be(1), sampleEntry);
    }

    finalize() {
      if (this.videoSamples.length === 0) throw new Error("No video frames encoded.");
      const hasAudio = this.audioCodec && this.audioSamples.length > 0;

      // Video timings in 90 kHz ticks
      const vScale = 90000;
      const defaultVTick = Math.round(vScale / this.fps);
      const vDurs = [];
      let vTotalTicks = 0;
      for (let i = 0; i < this.videoSamples.length; i++) {
        let d;
        if (i + 1 < this.videoSamples.length) {
          d = Math.round(((this.videoSamples[i + 1].tsUs - this.videoSamples[i].tsUs) * vScale) / 1e6);
        } else if (this.videoSamples[i].durUs > 0) {
          d = Math.round((this.videoSamples[i].durUs * vScale) / 1e6);
        } else {
          d = defaultVTick;
        }
        if (d <= 0) d = defaultVTick;
        vDurs.push(d);
        vTotalTicks += d;
      }
      const vDurMs = Math.round((vTotalTicks * 1000) / vScale);

      // Audio timings in sampleRate ticks (Opus always uses 48000 timescale in MP4!)
      const aScale = this.audioCodec === "Opus" ? 48000 : this.audioSampleRate;
      const aDurs = [];
      let aTotalTicks = 0;
      if (hasAudio) {
        const defATick = this.audioCodec === "Opus" ? 960 : 1024;
        for (let i = 0; i < this.audioSamples.length; i++) {
          let d;
          if (i + 1 < this.audioSamples.length) {
            d = Math.round(((this.audioSamples[i + 1].tsUs - this.audioSamples[i].tsUs) * aScale) / 1e6);
          } else if (this.audioSamples[i].durUs > 0) {
            d = Math.round((this.audioSamples[i].durUs * aScale) / 1e6);
          } else {
            d = defATick;
          }
          if (d <= 0) d = defATick;
          aDurs.push(d);
          aTotalTicks += d;
        }
      }
      const aDurMs = hasAudio ? Math.round((aTotalTicks * 1000) / aScale) : 0;
      const movieDurMs = Math.max(vDurMs, aDurMs);

      // Compute relative byte offsets inside mdat payload
      const mdatParts = [];
      const vRelOffsets = [];
      const aRelOffsets = [];
      let rel = 0;
      for (let i = 0; i < this.videoSamples.length; i++) {
        vRelOffsets.push(rel);
        mdatParts.push(this.videoSamples[i].data);
        rel += this.videoSamples[i].data.byteLength;
      }
      if (hasAudio) {
        for (let i = 0; i < this.audioSamples.length; i++) {
          aRelOffsets.push(rel);
          mdatParts.push(this.audioSamples[i].data);
          rel += this.audioSamples[i].data.byteLength;
        }
      }

      const brands = this.videoCodec === "avc1"
        ? ["isom", "iso2", "avc1", "mp41"]
        : ["isom", "iso2", "mp41"];
      const ftyp = box(
        "ftyp",
        asciiBytes("isom"),
        u32be(0x200),
        ...brands.map(asciiBytes)
      );

      const buildMoov = (mdatDataStart) => {
        const mvhdBody = new Uint8Array(96);
        const mdv = new DataView(mvhdBody.buffer);
        mdv.setUint32(8, 1000, false); // movie timescale = 1000 (ms)
        mdv.setUint32(12, movieDurMs >>> 0, false);
        mdv.setUint32(16, 0x00010000, false); // rate 1.0
        mdv.setUint16(20, 0x0100, false);     // volume 1.0
        mdv.setUint32(32, 0x00010000, false); // unity matrix
        mdv.setUint32(48, 0x00010000, false);
        mdv.setUint32(64, 0x40000000, false);
        mdv.setUint32(92, hasAudio ? 3 : 2, false); // next_track_ID
        const mvhd = fullBox("mvhd", 0, 0, mvhdBody);

        const vStco = this._buildStco(vRelOffsets.map((o) => mdatDataStart + o));
        const vStbl = box(
          "stbl",
          this._buildVideoStsd(),
          this._buildStts(vDurs),
          this._buildStss(this.videoSamples),
          this._buildStsc(),
          this._buildStsz(this.videoSamples),
          vStco
        );
        const vMinf = box("minf", fullBox("vmhd", 0, 1, new Uint8Array(8)), this._buildDinf(), vStbl);
        const vMdia = box("mdia", this._buildMdhd(vScale, vTotalTicks), this._buildHdlr("vide", "VideoHandler"), vMinf);
        const vTrak = box("trak", this._buildTkhd(1, vDurMs, true), vMdia);

        const tracks = [vTrak];
        if (hasAudio) {
          const aStco = this._buildStco(aRelOffsets.map((o) => mdatDataStart + o));
          const aStbl = box(
            "stbl",
            this._buildAudioStsd(),
            this._buildStts(aDurs),
            this._buildStsc(),
            this._buildStsz(this.audioSamples),
            aStco
          );
          const aMinf = box("minf", fullBox("smhd", 0, 0, new Uint8Array(4)), this._buildDinf(), aStbl);
          const aMdia = box("mdia", this._buildMdhd(aScale, aTotalTicks), this._buildHdlr("soun", "SoundHandler"), aMinf);
          const aTrak = box("trak", this._buildTkhd(2, aDurMs, false), aMdia);
          tracks.push(aTrak);
        }

        return box("moov", mvhd, ...tracks);
      };

      // Two-pass +faststart: measure moov size, then place moov BEFORE mdat with exact offsets!
      const moovDummy = buildMoov(0);
      const mdatDataStart = ftyp.byteLength + moovDummy.byteLength + 8;
      const moov = buildMoov(mdatDataStart);
      const mdat = box("mdat", ...mdatParts);
      return concatU8([ftyp, moov, mdat]);
    }
  }

  return { MP4Muxer };
});
