import Foundation
import Vision
import AppKit
let input=URL(fileURLWithPath:CommandLine.arguments[1]);let output=URL(fileURLWithPath:CommandLine.arguments[2])
let files=try FileManager.default.contentsOfDirectory(at:input,includingPropertiesForKeys:nil).filter{$0.pathExtension=="png"}.sorted{$0.lastPathComponent<$1.lastPathComponent}
var results:[[String:Any]]=[]
for file in files {
 autoreleasepool {
  do {let req=VNRecognizeTextRequest();req.recognitionLevel = .accurate;req.usesLanguageCorrection=false
   try VNImageRequestHandler(url:file,options:[:]).perform([req])
   let texts=(req.results ?? []).compactMap{r -> [String:Any]? in
    guard let text=r.topCandidates(1).first else{return nil};let b=r.boundingBox
    return ["text":text.string,"confidence":text.confidence,"x":b.minX,"y":1-b.maxY,"width":b.width,"height":b.height]
   };results.append(["file":file.lastPathComponent,"texts":texts])
  } catch {results.append(["file":file.lastPathComponent,"error":"\(error)"])}
 }
 if results.count % 40 == 0 {print("OCR \(results.count)/\(files.count)")}
}
try JSONSerialization.data(withJSONObject:results,options:[.prettyPrinted,.sortedKeys]).write(to:output)
