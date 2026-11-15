declare namespace Cloudflare {
  interface Env {
    DB?: D1Database;
    BUCKET?: R2Bucket;
    MANGA_LAB_PUBLIC?: string;
    MANGA_LAB_WRITE_TOKEN?: string;
  }
}
