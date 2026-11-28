package taxonomy

import com.johnsnowlabs.nlp.pretrained.{ResourceDownloader, ResourceMetadata, ResourceRequest, S3ResourceDownloader}
import com.johnsnowlabs.util.Version

import java.io.{FileWriter, PrintWriter}

/** Stands in for one of Spark NLP's S3 downloaders. The real pretrained() code builds every
  * request; this records what the real resolveLink picks for it, with libVersion and
  * sparkVersion pinned, and refuses to download anything.
  */
final class RecordingDownloader(val real: S3ResourceDownloader, out: PrintWriter, lib: Version, spark: Version)
    extends ResourceDownloader {

  private def pin(r: ResourceRequest): ResourceRequest = r.copy(libVersion = lib, sparkVersion = spark)

  private def resolveSafely(r: ResourceRequest): Either[String, Option[ResourceMetadata]] =
    try Right(real.resolveLink(r))
    catch { case e: Throwable => Left(s"${e.getClass.getSimpleName}: ${e.getMessage}") }

  override def getDownloadSize(request: ResourceRequest): Option[Long] = {
    val pinned = pin(request)
    val size =
      try real.getDownloadSize(pinned)
      catch { case _: Throwable => None }
    RecorderBridge.write(out, "size", pinned, resolveSafely(pinned), size)
    size
  }

  override def download(request: ResourceRequest): Option[String] = {
    val pinned = pin(request)
    RecorderBridge.write(out, "download", pinned, resolveSafely(pinned), None)
    None
  }

  override def downloadMetadataIfNeed(folder: String): List[ResourceMetadata] =
    real.downloadMetadataIfNeed(folder)

  override def clearCache(request: ResourceRequest): Unit = ()

  override def downloadAndUnzipFile(s3FilePath: String, unzip: Boolean): Option[String] =
    throw new IllegalStateException("recorder: no downloads")
}

object RecorderBridge {
  @volatile private var callId: String = ""
  @volatile private var out: PrintWriter = _

  def install(outPath: String, libVersion: String, sparkVersion: String): Unit = {
    close()
    out = new PrintWriter(new FileWriter(outPath, true), true)
    val lib = Version.parse(libVersion)
    val spark = Version.parse(sparkVersion)
    def wrap(d: ResourceDownloader): ResourceDownloader = d match {
      case s3: S3ResourceDownloader => new RecordingDownloader(s3, out, lib, spark)
      case rec: RecordingDownloader => new RecordingDownloader(rec.real, out, lib, spark)
      case other => throw new IllegalStateException(s"unexpected downloader ${other.getClass}")
    }
    ResourceDownloader.publicDownloader = wrap(ResourceDownloader.publicDownloader)
    ResourceDownloader.privateDownloader = wrap(ResourceDownloader.privateDownloader)
    ResourceDownloader.communityDownloader = wrap(ResourceDownloader.communityDownloader)
  }

  def setCallId(id: String): Unit = callId = id

  def close(): Unit = if (out != null) out.close()

  private def q(s: String): String = {
    val sb = new StringBuilder("\"")
    s.foreach {
      case '"' => sb.append("\\\"")
      case '\\' => sb.append("\\\\")
      case '\n' => sb.append("\\n")
      case '\r' => sb.append("\\r")
      case '\t' => sb.append("\\t")
      case c if c < ' ' => sb.append(f"\\u${c.toInt}%04x")
      case c => sb.append(c)
    }
    sb.append('"').toString
  }

  private def opt(o: Option[String]): String = o.map(q).getOrElse("null")

  private def requestJson(r: ResourceRequest): String =
    s"""{"name":${q(r.name)},"language":${opt(r.language)},"folder":${q(r.folder)},""" +
      s""""annotator":${opt(r.annotator)},"engine":${opt(r.engine)},""" +
      s""""skipPreferredEngine":${r.skipPreferredEngine},"libVersion":${q(r.libVersion.toString)},""" +
      s""""sparkVersion":${q(r.sparkVersion.toString)}}"""

  private def resolvedJson(m: ResourceMetadata): String =
    s"""{"key":${q(m.key)},"fileName":${q(m.fileName)},"isZipped":${m.isZipped},""" +
      s""""name":${q(m.name)},"language":${opt(m.language)},"engine":${opt(m.engine)},""" +
      s""""annotator":${opt(m.annotator)},"libVersion":${opt(m.libVersion.map(_.toString))},""" +
      s""""sparkVersion":${opt(m.sparkVersion.map(_.toString))},"time":${m.time.getTime}}"""

  private[taxonomy] def write(
      w: PrintWriter,
      phase: String,
      r: ResourceRequest,
      resolved: Either[String, Option[ResourceMetadata]],
      size: Option[Long]): Unit = synchronized {
    val resolvedField = resolved match {
      case Right(Some(m)) => resolvedJson(m)
      case _ => "null"
    }
    val errorField = resolved.left.toOption.map(q).getOrElse("null")
    w.println(
      s"""{"call_id":${q(callId)},"phase":${q(phase)},"request":${requestJson(r)},""" +
        s""""resolved":$resolvedField,"size_bytes":${size.map(_.toString).getOrElse("null")},"error":$errorField}""")
  }
}
