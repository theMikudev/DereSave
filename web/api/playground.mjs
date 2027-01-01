import {scanPublic} from '../lib/public-scan.mjs';
import {released} from '../lib/released.mjs';
import {json} from '../lib/studio.mjs';
export function GET(){return json({error:'method_not_allowed'},405,{'Allow':'POST'})}
export function POST(request){return scanPublic(request,released)}
