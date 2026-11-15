import type { Metadata } from 'next';
import './globals.css';
import './lab-workspace.css';
export const metadata:Metadata={title:'Manga Lab · ECS 174A',description:'A living record of manga colorization experiments.'};
export default function RootLayout({children}:{children:React.ReactNode}){return <html lang="en"><body>{children}</body></html>;}
